# SPDX-FileCopyrightText: 2026 Henrik Hörter
# SPDX-License-Identifier: Apache-2.0
import cProfile
import pstats
import numpy as np
import pyarrow.parquet as pq
import pyarrow as pa
import io
from concurrent.futures import ThreadPoolExecutor, as_completed
import argparse
import re
import logging
import pandas as pd
from datetime import datetime, timedelta, timezone
from itertools import groupby
from pathlib import Path
from collections import defaultdict
from typing import Iterator, Iterable
from dataclasses import dataclass

from seguro.common import config
from seguro.common.store import Client

LOCAL_TMP = ".LOCAL/"
REMOTE_FOLDER = "data/measurements/"
MERGED_DIR = "merged/"

SAMPLE_K = 4

MAX_SAMPLES_PER_FILE = 250
rng = np.random.default_rng()


@dataclass
class TableGapStats:
    first_ts_ns: int | None
    last_ts_ns: int | None
    downtime_ns: int = 0
    gap_count: int = 0
    longest_outage_ns: int = 0


@dataclass
class UptimeReport:
    total_duration: timedelta
    uptime_duration: timedelta
    uptime_pct: float
    total_downtime: timedelta
    gap_count: int
    longest_outage: timedelta


def resolve_timeframe(start_input: str, end_or_duration) -> tuple[datetime, datetime]:

    start_dt = datetime.fromisoformat(start_input)

    if start_dt.tzinfo is None:  # check for timezone
        start_dt = start_dt.replace(tzinfo=timezone.utc)

    if isinstance(end_or_duration, timedelta):
        end_dt = start_dt + end_or_duration  # is duration
    else:
        end_dt = datetime.fromisoformat(end_or_duration)
        if end_dt.tzinfo is None:
            end_dt = end_dt.replace(tzinfo=timezone.utc)

    return start_dt, end_dt


def fetch_candidates(
    start_dt: datetime, end_dt: datetime, path: str, client: Client | None = None
) -> list[str]:  # generalized fetch candidates function
    """
    fetch candidate object keys from store within [start_dt, end_dt] bounds
    stops requesting additional pages as soon as an object key exceeds end_dt
    """

    if path.endswith("/"):
        remotepath = path
    else:
        remotepath = path + "/"

    # REMOTE CASE
    if client is not None:
        remotepath = remotepath.removeprefix("s3:")
        start_after_key = f"{REMOTE_FOLDER + remotepath}{(start_dt - timedelta(seconds=1)).isoformat()}.parquet"
        end_key = f"{REMOTE_FOLDER + remotepath}{end_dt.isoformat()}.parquet"

        objects = client.client.list_objects(
            bucket_name=client.bucket,
            prefix=REMOTE_FOLDER + remotepath,
            start_after=start_after_key,
        )

        candidate_keys = []

        for object in objects:
            key = object.object_name
            # EXIT LIMIT: Stop as soon as keys exceed end_dt
            if key > end_key:
                break

            candidate_keys.append(key)

    # LOCAL CASE
    else:
        candidate_keys = sorted(Path(path).rglob("*.parquet"))

    if not candidate_keys:
        print("candidate keys empty")

    return candidate_keys


def parse_duration(value: str) -> timedelta:
    matches = re.findall(r"(\d+)(d|h|min|s)", value)

    if not matches:
        raise ValueError("Duration must look like '5h', '30min', '1h30min', or '2d4h15min'")

    total = timedelta()

    for amount_str, unit in matches:
        amount = int(amount_str)

        if unit == "d":
            total += timedelta(days=amount)
        elif unit == "h":
            total += timedelta(hours=amount)
        elif unit == "min":
            total += timedelta(minutes=amount)
        elif unit == "s":
            total += timedelta(seconds=amount)
    return total


def stream_remote_tables(
    client: Client, sorted_candidates: list[str], max_workers: int = 32
) -> Iterator[tuple[int, str, pa.Table]]:

    def _download_and_parse(idx: int, candidate: str):
        # Fetch directly into bytes buffer
        # work with http response object to avoid disk I/O
        response = client.client.get_object(client.bucket, candidate)

        try:
            data_bytes = response.read()
        finally:
            response.close()
            response.release_conn()

        table = pq.read_table(io.BytesIO(data_bytes))

        return idx, candidate, table

    # Parallel download & sort file to correct position
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = [
            executor.submit(_download_and_parse, idx, candidate) for idx, candidate in enumerate(sorted_candidates)
        ]
        for future in as_completed(futures):
            idx, candidate, table = future.result()
            yield idx, candidate, table


def stream_local_tables(sorted_paths: list[str]) -> Iterator[tuple[int, str, pa.Table]]:
    for idx, path in enumerate(sorted_paths):
        yield idx, str(path), pq.read_table(path)


# extract ns timestamp and calculates diff between them
def _extract_diffs_from_table(table: pa.Table, candidate: str) -> tuple[np.ndarray, np.ndarray]:

    index_cols = (table.schema.pandas_metadata or {}).get("index_columns", [])
    index_col = next((c for c in index_cols if isinstance(c, str) and c in table.column_names), None)

    if index_col is None and "__index_level_0__" in table.column_names:
        index_col = "__index_level_0__"

    if index_col is None:
        raise KeyError(f"No timestamp index column found in '{candidate}'")

    col = table.column(index_col)

    if pa.types.is_timestamp(col.type):
        ts_ns = col.cast(pa.timestamp("ns")).cast(pa.int64()).to_numpy(zero_copy_only=False)
    else:
        ts_ns = pd.to_datetime(col.to_pandas(), unit="ns").to_numpy(dtype="datetime64[ns]").astype("int64")
    diffs_ns = np.diff(ts_ns)

    if len(diffs_ns) > 0 and np.any(diffs_ns < 0):
        logging.warning(f"Timestamps in '{Path(candidate).stem}' are not monotonically increasing.")

    return ts_ns, diffs_ns


# returns random subsample of diffs to calculate threshold and not blow up memory
def _sample_diffs(diffs_ns: np.ndarray) -> np.ndarray:
    if len(diffs_ns) > MAX_SAMPLES_PER_FILE:
        sample_idx = rng.choice(len(diffs_ns), size=MAX_SAMPLES_PER_FILE, replace=False)
        return diffs_ns[sample_idx]
    return diffs_ns


# Validate single tables sample intervals against global threshold
def _validate_sample_gaps(table: pa.Table, candidate: str, median_ns: float, upper_ns: float, lower_ns: float):
    ts_ns, diffs_ns = _extract_diffs_from_table(table, candidate)
    candidate_stem = Path(candidate).stem

    if len(ts_ns) == 0:
        logging.warning(f"'{candidate_stem}' is empty")
        return TableGapStats(None, None)
    elif len(ts_ns) == 1:
        logging.warning(f"Not enough sample points in '{candidate_stem}' to evaluate timesteps.")
        return TableGapStats(int(ts_ns[0]), int(ts_ns[0]))

    expected = pd.Timedelta(median_ns, unit="ns")
    gap_positions = np.flatnonzero(diffs_ns > upper_ns)
    short_positions = np.flatnonzero((diffs_ns <= 0) | (diffs_ns < lower_ns))
    table_downtime_ns = 0
    longest_outage_ns = 0

    if len(gap_positions) > 0 or len(short_positions) > 0:
        timestamps = pd.to_datetime(ts_ns, unit="ns")

        for pos in gap_positions:
            logging.warning(
                f"Sample gap detected in '{candidate_stem}' between '{timestamps[int(pos)]}' "
                f"and '{timestamps[int(pos + 1)]}': "
                f"Difference is {pd.Timedelta(int(diffs_ns[pos]), unit='ns').round('s')} "
                f"(Expected ~{expected.round('s')}, Threshold: {pd.Timedelta(int(upper_ns), unit='ns').round('s')})"
            )
            downtime_ns = max(0, diffs_ns[pos] - median_ns)
            table_downtime_ns += downtime_ns
            longest_outage_ns = max(longest_outage_ns, downtime_ns)

        for pos in short_positions:
            logging.warning(
                f"Too short sample interval in '{candidate_stem}' between '{timestamps[int(pos)]}' "
                f"and '{timestamps[int(pos + 1)]}': "
                f"Difference is {pd.Timedelta(int(diffs_ns[pos]), unit='ns').round('s')} "
                f"(Expected ~{expected.round('s')}, Threshold: {pd.Timedelta(int(lower_ns), unit='ns').round('s')})"
            )

    return TableGapStats(int(ts_ns[0]), int(ts_ns[-1]), table_downtime_ns, len(gap_positions), longest_outage_ns)


# calculate global MAD across all files, validate sample gaps and return ordered and parsed filename_dates and tables
def process_parquet_stream(
    table_stream: Iterable[tuple[int, str, pa.Table]],
    total_files: int,
    sample_k: float,
    start_dt: datetime,
    end_dt: datetime,
) -> tuple[list[pa.Table], list[datetime | None], UptimeReport]:

    tables: list[pa.Table] = [None] * total_files
    names: list[str] = [""] * total_files
    filename_dates: list[datetime | None] = [None] * total_files
    sampled_diffs_list: list[np.ndarray | None] = [None] * total_files

    for idx, name, table in table_stream:
        tables[idx] = table
        names[idx] = name

        clean_name = Path(name).stem
        filename_dates[idx] = datetime.fromisoformat(clean_name)

        _, diffs_ns = _extract_diffs_from_table(table, name)
        sampled_diffs_list[idx] = _sample_diffs(diffs_ns)

    # compute threshold

    total_downtime_ns = 0
    gap_count = 0
    longest_outage_ns = 0
    global_first_ts_ns: int | None = None
    prev_last_ts_ns: int | None = None
    prev_name: str | None = None

    valid_samples = [s for s in sampled_diffs_list if s is not None and len(s) > 0]
    if valid_samples:
        global_sample_ns = np.concatenate(valid_samples)
        # TODO here free sampled_diffs_list and valid samples?
        del sampled_diffs_list

        median_ns = float(np.median(global_sample_ns))
        mad_ns = max(1.4826 * float(np.median(np.abs(global_sample_ns - median_ns))), 0.01 * median_ns)
        upper_ns = median_ns + sample_k * mad_ns
        lower_ns = median_ns - sample_k * mad_ns

        # TODO free global_sample_ns
        del global_sample_ns

        # check gaps between each file/table
        for name, table in zip(names, tables):
            stats = _validate_sample_gaps(table, name, median_ns, upper_ns, lower_ns)
            if stats.first_ts_ns is None:
                continue

            if global_first_ts_ns is None:
                global_first_ts_ns = stats.first_ts_ns

            # collect intra-file stats
            total_downtime_ns += stats.downtime_ns
            gap_count += stats.gap_count
            longest_outage_ns = max(longest_outage_ns, stats.longest_outage_ns)

            if prev_last_ts_ns is not None and prev_name is not None:
                inter_diff_ns = stats.first_ts_ns - prev_last_ts_ns
                expected_td = pd.Timedelta(int(median_ns), unit="ns")
                if inter_diff_ns > upper_ns:
                    downtime_ns = max(0, int(inter_diff_ns - median_ns))
                    total_downtime_ns += downtime_ns
                    gap_count += 1
                    longest_outage_ns = max(longest_outage_ns, downtime_ns)
                    logging.warning(
                        f"Inbetween file time gap detected between '{Path(prev_name).stem}'"
                        f"and '{Path(name).stem}': "
                        f"Difference is {pd.Timedelta(inter_diff_ns, unit='ns').round('s')} "
                        f"(Expected ~{expected_td.round('s')}, "
                        f"Threshold: {pd.Timedelta(int(upper_ns), unit='ns').round('s')})"
                    )
                elif inter_diff_ns <= 0 or inter_diff_ns < lower_ns:
                    logging.warning(
                        f"Too short / overlapping inter-file interval between '{Path(prev_name).stem}' "
                        f"and '{Path(name).stem}': "
                        f"Difference is {pd.Timedelta(inter_diff_ns, unit='ns').round('s')} "
                        f"(Expected ~{expected_td.round('s')}, "
                        f"Threshold: {pd.Timedelta(int(lower_ns), unit='ns').round('s')})"
                    )
            prev_last_ts_ns = stats.last_ts_ns
            prev_name = name

    # check file gaps
    start_ns = int(pd.Timestamp(start_dt).value)
    end_ns = int(pd.Timestamp(end_dt).value)

    if global_first_ts_ns is None or prev_last_ts_ns is None or not valid_samples:
        total_downtime_ns = max(0, end_ns - start_ns)
        gap_count = 1
        longest_outage_ns = total_downtime_ns
    else:
        expected_td = pd.Timedelta(int(median_ns), unit="ns")
        upper_td = pd.Timedelta(int(upper_ns), unit="ns")

        start_diff_ns = global_first_ts_ns - start_ns
        if start_diff_ns > upper_ns:
            downtime_ns = max(0, int(start_diff_ns - median_ns))
            total_downtime_ns += downtime_ns
            gap_count += 1
            longest_outage_ns = max(longest_outage_ns, downtime_ns)
            logging.warning(
                f"Time gap detected between start date '{start_dt}' "
                f"and first sample '{pd.Timestamp(global_first_ts_ns, unit='ns', tz='UTC').round('s')}': "
                f"Difference is {pd.Timedelta(start_diff_ns, unit='ns').round('s')} "
                f"(Expected ~{expected_td.round('s')}, Threshold: {upper_td.round('s')})"
            )
        end_diff_ns = end_ns - prev_last_ts_ns
        if end_diff_ns > upper_ns:
            downtime_ns = max(0, int(end_diff_ns - median_ns))
            total_downtime_ns += downtime_ns
            gap_count += 1
            longest_outage_ns = max(longest_outage_ns, downtime_ns)
            logging.warning(
                f"Time gap detected between last sample "
                f"'{pd.Timestamp(prev_last_ts_ns, unit='ns', tz='UTC').round('s')}' and end date '{end_dt}': "
                f"Difference is {pd.Timedelta(end_diff_ns, unit='ns').round('s')} "
                f"(Expected ~{expected_td.round('s')}, Threshold: {upper_td.round('s')})"
            )

    total_duration = end_dt - start_dt
    total_downtime = pd.Timedelta(total_downtime_ns, unit="ns").round("s").to_pytimedelta()
    uptime_duration = max(timedelta(), total_duration - total_downtime)
    uptime_pct = max(0.0, min(100.0, (uptime_duration / total_duration) * 100))

    uptime_report = UptimeReport(
        total_duration=total_duration,
        uptime_duration=uptime_duration,
        uptime_pct=uptime_pct,
        total_downtime=total_downtime,
        gap_count=gap_count,
        longest_outage=pd.Timedelta(longest_outage_ns, unit="ns").round("s").to_pytimedelta(),
    )

    return tables, filename_dates, uptime_report


def merge(data: zip, output_path: str, recurrence: str):

    Path(MERGED_DIR).mkdir(parents=True, exist_ok=True)

    def extract_calendar_date(pair):
        return pair[0].date()

    def concat_and_save(tables, destination: str):
        merged_table = pa.concat_tables(tables, promote_options="default")
        pq.write_table(merged_table, destination)
        logging.info(f"Saved: {destination}")

    # Download
    # Open + Load
    if recurrence == "single":
        tables_to_merge = [table for _, table in data]
        dir = output_path
        Path(dir).mkdir(parents=True, exist_ok=True)
        path = dir + "merged.parquet"
        concat_and_save(tables_to_merge, path)
        return

    weekly_tables = defaultdict(list)
    monthly_tables = defaultdict(list)

    # merge daily files, collect data tables and add them to the right week/month
    for current_date, group in groupby(data, key=extract_calendar_date):

        daily_tables = [table for _, table in group]

        if "daily" in recurrence:
            dir = output_path + "daily/"
            Path(dir).mkdir(parents=True, exist_ok=True)
            path = dir + f"{current_date}.parquet"
            concat_and_save(daily_tables, path)

        week_key = (current_date.isocalendar().year, current_date.isocalendar().week)
        weekly_tables[week_key].extend(daily_tables)

        month_key = (current_date.year, current_date.month)
        monthly_tables[month_key].extend(daily_tables)

    if "weekly" in recurrence:
        for (year, week), tables in weekly_tables.items():
            dir = output_path + "weekly/"
            Path(dir).mkdir(parents=True, exist_ok=True)
            path = dir + f"{year}_CW_{week:02d}.parquet"
            concat_and_save(tables, path)

    if "monthly" in recurrence:
        for (year, month), tables in monthly_tables.items():
            dir = output_path + "monthly/"
            Path(dir).mkdir(parents=True, exist_ok=True)
            path = dir + f"{year}_{month:02d}.parquet"
            concat_and_save(tables, path)

    return


def parquet_merger(args):

    if args.end is not None and args.duration is None:
        start_dt, end_dt = resolve_timeframe(args.start, args.end)

    if args.end is None and args.duration is not None:
        start_dt, end_dt = resolve_timeframe(args.start, parse_duration(args.duration))

    total_duration = end_dt - start_dt
    if total_duration <= timedelta(0):
        logging.error("Invalid timeframe: end_dt must be greater than start_dt.")
        return

    logging.info(f"start: {start_dt.isoformat()}, end: {end_dt.isoformat()}")

    if args.path.startswith("s3:"):
        client = Client()
        sorted_candidates = fetch_candidates(start_dt, end_dt, args.path, client)
        stream = stream_remote_tables(client, sorted_candidates)
    else:
        sorted_candidates = fetch_candidates(start_dt, end_dt, args.path)
        stream = stream_local_tables(sorted_candidates)

    tables, filename_dates, uptime_report = process_parquet_stream(
        stream, total_files=len(sorted_candidates), sample_k=SAMPLE_K, start_dt=start_dt, end_dt=end_dt
    )

    report = (
        f"\n--- Uptime Report ---\n"
        f"Total Window:    {uptime_report.total_duration}\n"
        f"Total Uptime:    {uptime_report.uptime_duration} ({uptime_report.uptime_pct:.2f}%)\n"
        f"Total Downtime:  {uptime_report.total_downtime}\n"
        f"Outage Count:    {uptime_report.gap_count}\n"
        f"Longest Outage:  {uptime_report.longest_outage}\n"
        f"---------------------"
        f"\nTotal number of merged files: {len(sorted_candidates)}"
    )
    logging.info(report)

    data = zip(filename_dates, tables)

    merge(data=data, output_path=args.output, recurrence=args.recurrence)

    return 0


def main():
    parser = argparse.ArgumentParser(
        prog="parquet_merge", description="Combine multiple data files in parquet format to one file"
    )

    parser.add_argument(
        "-l",
        "--log-level",
        default="debug" if config.DEBUG else "info",
        help="Logging level",
        choices=["debug", "info", "warn", "error", "critical"],
    )

    parser.add_argument("-s", "--start", required=True, type=str, help="Start-Timestamp in ISO 8601 format")

    group = parser.add_mutually_exclusive_group(required=True)  # allows to either have --end or --duration flag
    group.add_argument("-e", "--end", type=str, help="End-Timestamp in ISO 8601 format")
    group.add_argument("-d", "--duration", type=str, help="Duration starting from start-timestamp")

    parser.add_argument(
        "-p",
        "--path",
        default="demo-data",
        type=str,
        help="Path to merge sample data from. String in format s3:<location-id>/<device_id>/<point_id>, "
        "for local merge provide path to directory where daily files are stored",
    )

    parser.add_argument(
        "-o",
        "--output",
        default=MERGED_DIR,  # + "merged.parquet",
        type=str,
        help="Path or directory where to store merged file",
    )

    parser.add_argument(
        "-r",
        "--recurrence",
        default="single",
        type=str,
        help="Size of merged files: daily, weekly or monthly (day, week, month)",
    )

    parser.add_argument(
        "--logfile",
        default="app.log",
        type=str,
        help="Path of log file",
    )

    parser.set_defaults(func=parquet_merger)

    args = parser.parse_args()

    logging.basicConfig(
        level=logging.DEBUG if config.DEBUG else logging.INFO,
        format="%(levelname)s %(name)s %(message)s",
        handlers=[logging.FileHandler(args.logfile, mode="w"), logging.StreamHandler()],
    )

    if not args.output.endswith("/"):
        args.output = args.output + "/"

    if args.end is None and args.duration is None:
        parser.error("Use either --end or --duration, not both.")

    # profiler = cProfile.Profile()
    # profiler.enable()
    args.func(args)

    # profiler.disable()

    # stats = pstats.Stats(profiler).sort_stats("cumtime")
    # stats.print_stats(20)
    return


if __name__ == "__main__":
    main()
