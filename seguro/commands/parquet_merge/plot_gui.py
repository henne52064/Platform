# SPDX-FileCopyrightText: 2026 Henrik Hörter
# SPDX-License-Identifier: Apache-2.0

from datetime import datetime, date, time
import json
from pathlib import Path
import re
import pandas as pd
import pyarrow.parquet as pq
from nicegui import ui
import os

DATA_DIR = Path(os.getenv("DATA_DIR", "merged"))


RECURRENCES = ["daily", "weekly", "monthly"]

# Matplotlib tab10 color cycle
MATPLOTLIB_TAB10 = [
    "#1f77b4",
    "#ff7f0e",
    "#2ca02c",
    "#d62728",
    "#9467bd",
    "#8c564b",
    "#e377c2",
    "#7f7f7f",
    "#bcbd22",
    "#17becf",
]


# ---------------------------------------------------------------------------
# Filesystem discovery & data loading
# ---------------------------------------------------------------------------

def discover_tree(base: Path) -> dict[str, dict[str, dict[str, Path]]]:
    """
    Walk  merged/<gateway>/<device>/<measurement_point>/  and return a nested dict:
        { gateway: { device: { measurement_point: Path(merged/gw/dev/mp) } } }

    Adding a new device is as simple as placing its merged files in the right folder —
    the GUI picks it up automatically on page load or via Refresh Devices.
    """
    tree: dict[str, dict[str, dict[str, Path]]] = {}
    if not base.exists():
        return tree

    for gateway_dir in sorted(base.iterdir()):
        if not gateway_dir.is_dir():
            continue
        for device_dir in sorted(gateway_dir.iterdir()):
            if not device_dir.is_dir():
                continue
            for point_dir in sorted(device_dir.iterdir()):
                if not point_dir.is_dir():
                    continue
                if any((point_dir / r).is_dir() for r in RECURRENCES):
                    (
                        tree
                        .setdefault(gateway_dir.name, {})
                        .setdefault(device_dir.name, {})
                    )[point_dir.name] = point_dir

    return tree


def available_recurrences(point_path: Path) -> list[str]:
    """Return the recurrence folders that actually exist for a given measurement point."""
    return [r for r in RECURRENCES if (point_path / r).is_dir()]


def get_available_signals(point_path: Path, recurrence: str) -> list[str]:
    """Read the schema from the first parquet file found and return signal column names."""
    target_dir = point_path / recurrence
    files = sorted(target_dir.glob("*.parquet"))
    if not files:
        return []
    schema = pq.read_schema(files[0])
    return [name for name in schema.names if name.startswith("signal")]


def _file_overlaps_dates(path: Path, recurrence: str, start_d: date, end_d: date) -> bool:
    """Check whether a merged parquet file overlaps [start_d, end_d]."""
    stem = path.stem
    try:
        if recurrence == "daily":
            f_date = datetime.fromisoformat(stem).date()
            return start_d <= f_date <= end_d

        if recurrence == "weekly" and "_CW_" in stem:
            year_str, week_str = stem.split("_CW_")
            week_start = date.fromisocalendar(int(year_str), int(week_str), 1)
            week_end = date.fromisocalendar(int(year_str), int(week_str), 7)
            return week_start <= end_d and week_end >= start_d

        if recurrence == "monthly" and "_" in stem:
            year_str, month_str = stem.split("_", maxsplit=1)
            year, month = int(year_str), int(month_str)
            month_start = date(year, month, 1)
            next_month = date(year + (month == 12), (month % 12) + 1, 1)
            return month_start <= end_d and next_month > start_d
    except ValueError:
        return True

    return True


def find_parquet_files(
    point_path: Path,
    recurrence: str,
    start_dt: datetime,
    end_dt: datetime,
) -> list[Path]:
    """Return parquet files inside point_path/recurrence/ that fall within [start_dt, end_dt]."""
    target_dir = point_path / recurrence
    if not target_dir.exists():
        return []

    start_d = start_dt.date()
    end_d = end_dt.date()
    return [
        p
        for p in sorted(target_dir.glob("*.parquet"))
        if _file_overlaps_dates(p, recurrence, start_d, end_d)
    ]


def parse_datetime_bounds(
    start_date_str: str,
    start_time_str: str,
    end_date_str: str,
    end_time_str: str,
) -> tuple[datetime, datetime]:
    """Parse date + time inputs into (start_dt, end_dt) and validate order."""
    s_date = datetime.strptime(start_date_str.strip(), "%Y-%m-%d").date()
    e_date = datetime.strptime(end_date_str.strip(), "%Y-%m-%d").date()

    def _parse_time(raw: str, default: time) -> time:
        text = raw.strip()
        if not text:
            return default
        for fmt in ("%H:%M:%S", "%H:%M"):
            try:
                return datetime.strptime(text, fmt).time()
            except ValueError:
                continue
        raise ValueError(f"Invalid time '{raw}'. Use HH:MM or HH:MM:SS")

    s_time = _parse_time(start_time_str, time(0, 0, 0))
    e_time = _parse_time(end_time_str, time(23, 59, 59))

    start_dt = datetime.combine(s_date, s_time)
    end_dt = datetime.combine(e_date, e_time)
    if start_dt > end_dt:
        raise ValueError("Start date/time must be before or equal to end date/time.")

    return start_dt, end_dt


def load_and_prepare_data(
    files: list[Path],
    selected_signals: list[str],
    start_dt: datetime,
    end_dt: datetime,
    max_points: int = 5000,
) -> pd.DataFrame:
    """Load only selected columns, slice to [start_dt, end_dt], and downsample if needed."""
    if not files or not selected_signals:
        return pd.DataFrame()

    dfs = [pd.read_parquet(f, columns=selected_signals) for f in files]
    combined = pd.concat(dfs).sort_index()

    s_ts = pd.Timestamp(start_dt)
    e_ts = pd.Timestamp(end_dt)
    if combined.index.tz is not None:
        s_ts = s_ts.tz_localize(combined.index.tz) if s_ts.tzinfo is None else s_ts.tz_convert(combined.index.tz)
        e_ts = e_ts.tz_localize(combined.index.tz) if e_ts.tzinfo is None else e_ts.tz_convert(combined.index.tz)

    combined = combined.loc[(combined.index >= s_ts) & (combined.index <= e_ts)]
    if combined.empty:
        return combined

    if len(combined) > max_points:
        rule = "1min" if len(combined) < 50_000 else "10min"
        combined = combined.resample(rule).mean().dropna(how="all")

    return combined


# ---------------------------------------------------------------------------
# Export Helpers (CSV per device & Matplotlib-style PNG)
# ---------------------------------------------------------------------------

def _sanitize_filename(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", name).strip("_")


def _ts_to_utc_ms(ts: datetime | pd.Timestamp) -> float:
    t = pd.Timestamp(ts)
    if t.tzinfo is None:
        t = t.tz_localize("UTC")
    else:
        t = t.tz_convert("UTC")
    return t.timestamp() * 1000.0


def build_device_csv_exports(panels: list["PlotPanel"]) -> list[tuple[str, str]]:
    """
    Group plotted DataFrames by device (<gateway>/<device>/<point>) and return
    [(filename, csv_text), ...] with one CSV file per device.
    """
    grouped: dict[str, list[pd.DataFrame]] = {}
    timeframes: dict[str, tuple[datetime, datetime]] = {}

    for panel in panels:
        if panel.plotted_df is None or panel.plotted_df.empty or panel.plotted_device is None:
            continue

        device_key = "/".join(panel.plotted_device)
        grouped.setdefault(device_key, []).append(panel.plotted_df)

        if panel.plotted_timeframe is not None:
            s_dt, e_dt = panel.plotted_timeframe
            if device_key not in timeframes:
                timeframes[device_key] = (s_dt, e_dt)
            else:
                prev_s, prev_e = timeframes[device_key]
                timeframes[device_key] = (min(prev_s, s_dt), max(prev_e, e_dt))

    exports: list[tuple[str, str]] = []
    for device_key, dfs in grouped.items():
        if len(dfs) == 1:
            merged_df = dfs[0]
        else:
            # Combine multiple plots of the same device without dropping columns or timestamps
            merged_df = dfs[0].copy()
            for extra_df in dfs[1:]:
                merged_df = merged_df.combine_first(extra_df)
            merged_df = merged_df.sort_index()

        safe_dev = _sanitize_filename(device_key)
        if device_key in timeframes:
            s_dt, e_dt = timeframes[device_key]
            filename = f"{safe_dev}_{s_dt:%Y%m%d_%H%M%S}_to_{e_dt:%Y%m%d_%H%M%S}.csv"
        else:
            filename = f"{safe_dev}.csv"

        csv_text = merged_df.to_csv(index_label="timestamp")
        exports.append((filename, csv_text))

    return exports


def build_matplotlib_png_payload(panels: list["PlotPanel"]) -> list[dict]:
    """Prepare JSON-serializable subplot payloads for the Matplotlib-style PNG renderer."""
    subplots = []
    for panel in panels:
        if panel.plotted_df is None or panel.plotted_df.empty or panel.plotted_device is None:
            continue
        df = panel.plotted_df
        device_label = " / ".join(panel.plotted_device)
        if panel.plotted_timeframe is not None:
            s_dt, e_dt = panel.plotted_timeframe
            title = f"{panel.title_label.text}: {device_label} ({s_dt:%Y-%m-%d %H:%M} to {e_dt:%Y-%m-%d %H:%M})"
            x_min = _ts_to_utc_ms(s_dt)
            x_max = _ts_to_utc_ms(e_dt)
        else:
            title = f"{panel.title_label.text}: {device_label}"
            x_min = _ts_to_utc_ms(df.index.min())
            x_max = _ts_to_utc_ms(df.index.max())

        x_ms = [_ts_to_utc_ms(ts) for ts in df.index]
        series = [
            {
                "name": col,
                "points": [
                    [t_ms, None if pd.isna(val) else float(val)]
                    for t_ms, val in zip(x_ms, df[col])
                ],
            }
            for col in df.columns
        ]

        subplots.append({
            "title": title,
            "xMin": x_min,
            "xMax": x_max,
            "series": series,
        })
    return subplots


def export_matplotlib_png_in_browser(subplots: list[dict], filename: str):
    """Render subplots onto an offscreen HiDPI HTML5 canvas styled like Matplotlib and download PNG."""
    payload_json = json.dumps(subplots)
    filename_json = json.dumps(filename)
    palette_json = json.dumps(MATPLOTLIB_TAB10)

    js = f"""
    (() => {{
        const subplots = {payload_json};
        const filename = {filename_json};
        const colors = {palette_json};
        if (!subplots.length) return;

        const scale = 2; // HiDPI (~150-200 dpi crispness)
        const figW = 1100;
        const subH = 440;
        const padTop = 20;
        const padBottom = 15;
        const figH = padTop + padBottom + subplots.length * subH;

        const canvas = document.createElement('canvas');
        canvas.width = figW * scale;
        canvas.height = figH * scale;
        const ctx = canvas.getContext('2d');
        ctx.scale(scale, scale);

        // Pure white Matplotlib figure background
        ctx.fillStyle = '#ffffff';
        ctx.fillRect(0, 0, figW, figH);

        const fontFamily = '"DejaVu Sans", Arial, Helvetica, sans-serif';

        function niceNum(range, round) {{
            const exp = Math.floor(Math.log10(range));
            const frac = range / Math.pow(10, exp);
            let niceFrac;
            if (round) {{
                if (frac < 1.5) niceFrac = 1;
                else if (frac < 3) niceFrac = 2;
                else if (frac < 7) niceFrac = 5;
                else niceFrac = 10;
            }} else {{
                if (frac <= 1) niceFrac = 1;
                else if (frac <= 2) niceFrac = 2;
                else if (frac <= 5) niceFrac = 5;
                else niceFrac = 10;
            }}
            return niceFrac * Math.pow(10, exp);
        }}

        function makeNumericTicks(minV, maxV, maxTicks = 6) {{
            const span = maxV - minV;
            if (span <= 0 || !Number.isFinite(span)) return [minV];
            const range = niceNum(span, false);
            const step = niceNum(range / (maxTicks - 1), true);
            const first = Math.ceil(minV / step) * step;
            const ticks = [];
            for (let v = first; v <= maxV + step * 1e-9; v += step) {{
                ticks.push(Math.abs(v) < step * 1e-12 ? 0 : v);
            }}
            return ticks;
        }}

        function formatNum(v) {{
            if (Math.abs(v) >= 1e5 || (Math.abs(v) > 0 && Math.abs(v) < 1e-3)) {{
                return v.toExponential(2);
            }}
            return Number(v.toPrecision(6)).toString();
        }}

        function pad2(n) {{
            return String(n).padStart(2, '0');
        }}

        function formatUtcTick(ms, spanMs) {{
            const d = new Date(ms);
            const mon = pad2(d.getUTCMonth() + 1);
            const day = pad2(d.getUTCDate());
            const hh = pad2(d.getUTCHours());
            const mm = pad2(d.getUTCMinutes());
            const ss = pad2(d.getUTCSeconds());
            if (spanMs > 4 * 86400 * 1000) {{
                return `${{d.getUTCFullYear()}}-${{mon}}-${{day}}`;
            }}
            if (spanMs > 3600 * 1000) {{
                return `${{mon}}-${{day}} ${{hh}}:${{mm}}`;
            }}
            return `${{hh}}:${{mm}}:${{ss}}`;
        }}

        subplots.forEach((sp, idx) => {{
            const topY = padTop + idx * subH;
            const margin = {{ left: 86, right: 32, top: 44, bottom: 58 }};
            const plotX = margin.left;
            const plotY = topY + margin.top;
            const plotW = figW - margin.left - margin.right;
            const plotH = subH - margin.top - margin.bottom;

            let xMin = sp.xMin;
            let xMax = sp.xMax;
            if (!Number.isFinite(xMin) || !Number.isFinite(xMax) || xMax <= xMin) {{
                xMin = (xMin || 0) - 1000;
                xMax = (xMin || 0) + 2000;
            }}

            // Find Y bounds across all series
            let yMin = Infinity;
            let yMax = -Infinity;
            for (const s of sp.series) {{
                for (const pt of s.points) {{
                    if (pt[1] !== null && Number.isFinite(pt[1])) {{
                        if (pt[1] < yMin) yMin = pt[1];
                        if (pt[1] > yMax) yMax = pt[1];
                    }}
                }}
            }}
            if (!Number.isFinite(yMin) || !Number.isFinite(yMax)) {{
                yMin = 0;
                yMax = 1;
            }} else if (yMin === yMax) {{
                const d = Math.abs(yMin) > 0 ? Math.abs(yMin) * 0.05 : 1;
                yMin -= d;
                yMax += d;
            }} else {{
                // Classic Matplotlib 5% vertical margin
                const pad = (yMax - yMin) * 0.05;
                yMin -= pad;
                yMax += pad;
            }}

            const xToPx = (x) => plotX + ((x - xMin) / (xMax - xMin)) * plotW;
            const yToPx = (y) => plotY + plotH - ((y - yMin) / (yMax - yMin)) * plotH;

            // Axes interior background
            ctx.fillStyle = '#ffffff';
            ctx.fillRect(plotX, plotY, plotW, plotH);

            // Gridlines (Matplotlib style subtle solid gray)
            const yTicks = makeNumericTicks(yMin, yMax, 6);
            const numXTicks = 6;
            const xTicks = [];
            for (let i = 0; i <= numXTicks; i++) {{
                xTicks.push(xMin + ((xMax - xMin) * i) / numXTicks);
            }}

            ctx.strokeStyle = '#d3d3d3';
            ctx.lineWidth = 0.8;
            for (const yt of yTicks) {{
                const py = Math.round(yToPx(yt)) + 0.5;
                ctx.beginPath();
                ctx.moveTo(plotX, py);
                ctx.lineTo(plotX + plotW, py);
                ctx.stroke();
            }}
            for (const xt of xTicks) {{
                const px = Math.round(xToPx(xt)) + 0.5;
                ctx.beginPath();
                ctx.moveTo(px, plotY);
                ctx.lineTo(px, plotY + plotH);
                ctx.stroke();
            }}

            // Plot series clipped inside axes box
            ctx.save();
            ctx.beginPath();
            ctx.rect(plotX, plotY, plotW, plotH);
            ctx.clip();

            sp.series.forEach((s, sIdx) => {{
                ctx.strokeStyle = colors[sIdx % colors.length];
                ctx.lineWidth = 1.5;
                ctx.lineJoin = 'round';
                ctx.beginPath();
                let penDown = false;
                for (const pt of s.points) {{
                    const xv = pt[0];
                    const yv = pt[1];
                    if (yv === null || !Number.isFinite(yv)) {{
                        penDown = false;
                        continue;
                    }}
                    const px = xToPx(xv);
                    const py = yToPx(yv);
                    if (!penDown) {{
                        ctx.moveTo(px, py);
                        penDown = true;
                    }} else {{
                        ctx.lineTo(px, py);
                    }}
                }}
                ctx.stroke();
            }});
            ctx.restore();

            // 4-sided Matplotlib black spines
            ctx.strokeStyle = '#000000';
            ctx.lineWidth = 1.0;
            ctx.strokeRect(plotX + 0.5, plotY + 0.5, plotW, plotH);

            // Ticks & tick labels
            ctx.fillStyle = '#000000';
            ctx.font = `11px ${{fontFamily}}`;

            // Y ticks (outward)
            ctx.textAlign = 'right';
            ctx.textBaseline = 'middle';
            for (const yt of yTicks) {{
                const py = yToPx(yt);
                if (py < plotY - 1 || py > plotY + plotH + 1) continue;
                ctx.beginPath();
                ctx.moveTo(plotX - 5, py);
                ctx.lineTo(plotX, py);
                ctx.stroke();
                ctx.fillText(formatNum(yt), plotX - 8, py);
            }}

            // X ticks (outward)
            ctx.textAlign = 'center';
            ctx.textBaseline = 'top';
            const spanMs = xMax - xMin;
            for (let i = 0; i < xTicks.length; i++) {{
                const xt = xTicks[i];
                const px = xToPx(xt);
                ctx.beginPath();
                ctx.moveTo(px, plotY + plotH);
                ctx.lineTo(px, plotY + plotH + 5);
                ctx.stroke();
                ctx.fillText(formatUtcTick(xt, spanMs), px, plotY + plotH + 8);
            }}

            // Title (centered above axes)
            ctx.fillStyle = '#000000';
            ctx.font = `13px ${{fontFamily}}`;
            ctx.textAlign = 'center';
            ctx.textBaseline = 'bottom';
            ctx.fillText(sp.title, plotX + plotW / 2, plotY - 10);

            // Axis labels
            ctx.font = `11.5px ${{fontFamily}}`;
            ctx.textAlign = 'center';
            ctx.textBaseline = 'top';
            ctx.fillText('Timestamp (UTC)', plotX + plotW / 2, plotY + plotH + 28);

            ctx.save();
            ctx.translate(22, plotY + plotH / 2);
            ctx.rotate(-Math.PI / 2);
            ctx.textAlign = 'center';
            ctx.textBaseline = 'top';
            ctx.fillText('Value', 0, 0);
            ctx.restore();

            // Framed Matplotlib-style legend in upper-right
            if (sp.series.length > 0) {{
                ctx.font = `10.5px ${{fontFamily}}`;
                const rowH = 18;
                const swatchW = 20;
                const padX = 10;
                const padY = 7;
                const maxCols = sp.series.length > 8 ? 2 : 1;
                const rowsPerCol = Math.ceil(sp.series.length / maxCols);
                const colWidths = new Array(maxCols).fill(0);

                sp.series.forEach((s, sIdx) => {{
                    const colIdx = Math.floor(sIdx / rowsPerCol);
                    const w = swatchW + 6 + ctx.measureText(s.name).width;
                    if (w > colWidths[colIdx]) colWidths[colIdx] = w;
                }});

                const legW = padX * 2 + colWidths.reduce((a, b) => a + b, 0) + (maxCols - 1) * 14;
                const legH = padY * 2 + rowsPerCol * rowH;
                const legX = plotX + plotW - legW - 10;
                const legY = plotY + 10;

                ctx.save();
                ctx.fillStyle = 'rgba(255, 255, 255, 0.88)';
                ctx.strokeStyle = '#cccccc';
                ctx.lineWidth = 1;
                ctx.beginPath();
                ctx.roundRect(legX, legY, legW, legH, 4);
                ctx.fill();
                ctx.stroke();

                ctx.textAlign = 'left';
                ctx.textBaseline = 'middle';
                sp.series.forEach((s, sIdx) => {{
                    const colIdx = Math.floor(sIdx / rowsPerCol);
                    const rowIdx = sIdx % rowsPerCol;
                    let xOffset = legX + padX;
                    for (let c = 0; c < colIdx; c++) xOffset += colWidths[c] + 14;
                    const yMid = legY + padY + rowIdx * rowH + rowH / 2;

                    ctx.strokeStyle = colors[sIdx % colors.length];
                    ctx.lineWidth = 1.8;
                    ctx.beginPath();
                    ctx.moveTo(xOffset, yMid);
                    ctx.lineTo(xOffset + swatchW, yMid);
                    ctx.stroke();

                    ctx.fillStyle = '#000000';
                    ctx.fillText(s.name, xOffset + swatchW + 6, yMid);
                }});
                ctx.restore();
            }}
        }});

        const link = document.createElement('a');
        link.href = canvas.toDataURL('image/png');
        link.download = filename;
        document.body.appendChild(link);
        link.click();
        link.remove();
    }})();
    """
    ui.run_javascript(js)


# ---------------------------------------------------------------------------
# Plot Panel Component
# ---------------------------------------------------------------------------

class PlotPanel:
    """Self-contained device + timeframe selector card with an ECharts plot."""

    def __init__(
        self,
        get_tree: callable,
        on_timeframe_change: callable,
        on_plot_triggered: callable,
        on_remove: callable,
    ):
        self._get_tree = get_tree
        self._on_timeframe_change = on_timeframe_change
        self._on_plot_triggered = on_plot_triggered
        self._on_remove = on_remove
        self._suppress_sync = False
        self.has_plotted = False
        self.plotted_df: pd.DataFrame | None = None
        self.plotted_device: tuple[str, str, str] | None = None
        self.plotted_timeframe: tuple[datetime, datetime] | None = None

        tree = self._get_tree()
        gateways = sorted(tree.keys())
        init_gw = gateways[0] if gateways else None
        init_devices = sorted(tree.get(init_gw, {}).keys()) if init_gw else []
        init_dev = init_devices[0] if init_devices else None
        init_points = sorted(tree.get(init_gw, {}).get(init_dev, {}).keys()) if init_dev else []
        init_pt = init_points[0] if init_points else None
        init_path = tree.get(init_gw, {}).get(init_dev, {}).get(init_pt) if init_pt else None
        init_recs = available_recurrences(init_path) if init_path else RECURRENCES
        init_rec = init_recs[0] if init_recs else "daily"
        init_sigs = get_available_signals(init_path, init_rec) if init_path else []
        init_sel_sigs = init_sigs[:2] if len(init_sigs) >= 2 else init_sigs

        with ui.card().classes("w-full p-4 shadow-md") as self.card:
            # Header row: Plot title + sync badge + per-panel export + Remove button
            with ui.row().classes("w-full items-center justify-between"):
                with ui.row().classes("items-center gap-2"):
                    self.title_label = ui.label("Plot 1").classes("text-lg font-bold")
                    self.sync_badge = ui.label("").classes("text-xs text-blue-600 font-medium")

                with ui.row().classes("items-center gap-1"):
                    self.csv_btn = ui.button(
                        "CSV",
                        icon="download",
                        on_click=self.export_single_csv,
                    ).props("flat dense")
                    self.png_btn = ui.button(
                        "PNG",
                        icon="image",
                        on_click=self.export_single_png,
                    ).props("flat dense")
                    self.remove_btn = ui.button(
                        "Remove",
                        icon="delete",
                        color="negative",
                        on_click=lambda: self._on_remove(self),
                    ).props("flat dense")

            # Row 1 — Device hierarchy selectors
            with ui.row().classes("w-full items-end gap-4 flex-wrap"):
                ui.label("Device:").classes("text-sm font-semibold self-center")

                self.gateway_select = ui.select(
                    options=gateways,
                    value=init_gw,
                    label="Gateway",
                    on_change=self._on_gateway_change,
                ).classes("w-40")

                self.device_select = ui.select(
                    options=init_devices,
                    value=init_dev,
                    label="Device",
                    on_change=self._on_device_change,
                ).classes("w-32")

                self.point_select = ui.select(
                    options=init_points,
                    value=init_pt,
                    label="Measurement Point",
                    on_change=self._on_point_change,
                ).classes("w-44")

                self.recurrence_select = ui.select(
                    options=init_recs,
                    value=init_rec,
                    label="Recurrence",
                    on_change=self._on_recurrence_change,
                ).classes("w-32")

            ui.separator()

            # Row 2 — Date & time settings + signal selector + plot button
            with ui.row().classes("w-full items-end gap-3 flex-wrap"):
                self.start_date_input = ui.input(
                    "Start Date (YYYY-MM-DD)",
                    value="2025-08-01",
                    on_change=self._handle_timeframe_edit,
                ).classes("w-40")
                self.start_time_input = ui.input(
                    "Start Time (HH:MM:SS)",
                    value="00:00:00",
                    on_change=self._handle_timeframe_edit,
                ).classes("w-36")

                self.end_date_input = ui.input(
                    "End Date (YYYY-MM-DD)",
                    value="2025-08-31",
                    on_change=self._handle_timeframe_edit,
                ).classes("w-40")
                self.end_time_input = ui.input(
                    "End Time (HH:MM:SS)",
                    value="23:59:59",
                    on_change=self._handle_timeframe_edit,
                ).classes("w-36")

                self.signal_select = ui.select(
                    options=init_sigs,
                    value=init_sel_sigs,
                    multiple=True,
                    label="Select Signals",
                ).classes("w-72")

                self.plot_btn = ui.button(
                    "Plot",
                    icon="show_chart",
                    on_click=self._handle_plot_click,
                ).classes("bg-blue-600 text-white")

            # Chart container
            self.chart = ui.echart({
                "title": {"text": "Select device and timeframe, then click Plot", "left": "center"},
                "tooltip": {"trigger": "axis"},
                "legend": {"top": "8%", "type": "scroll"},
                "grid": {"left": "3%", "right": "4%", "bottom": "15%", "containLabel": True},
                "toolbox": {
                    "feature": {
                        "dataZoom": {"yAxisIndex": "none"},
                        "restore": {},
                        "saveAsImage": {},
                    }
                },
                "xAxis": {"type": "time"},
                "yAxis": {"type": "value", "scale": True},
                "dataZoom": [
                    {"type": "inside"},
                    {"type": "slider", "bottom": "2%"},
                ],
                "series": [],
            }).classes("w-full h-[460px]")

            self.status_label = ui.label("").classes("text-gray-500 text-sm")

    def current_point_path(self) -> Path | None:
        tree = self._get_tree()
        gw = self.gateway_select.value
        dev = self.device_select.value
        mp = self.point_select.value
        if gw and dev and mp:
            return tree.get(gw, {}).get(dev, {}).get(mp)
        return None

    def refresh_device_options(self):
        """Re-sync gateway/device/point options after tree refresh without wiping valid selections."""
        tree = self._get_tree()
        gateways = sorted(tree.keys())
        gw = self.gateway_select.value if self.gateway_select.value in gateways else (gateways[0] if gateways else None)
        self.gateway_select.set_options(gateways, value=gw)
        self._on_gateway_change(preserve_existing=True)

    def _on_gateway_change(self, _e=None, preserve_existing: bool = False):
        tree = self._get_tree()
        gw = self.gateway_select.value
        devices = sorted(tree.get(gw, {}).keys()) if gw else []
        dev = (
            self.device_select.value
            if preserve_existing and self.device_select.value in devices
            else (devices[0] if devices else None)
        )
        self.device_select.set_options(devices, value=dev)
        self._on_device_change(preserve_existing=preserve_existing)

    def _on_device_change(self, _e=None, preserve_existing: bool = False):
        tree = self._get_tree()
        gw = self.gateway_select.value
        dev = self.device_select.value
        points = sorted(tree.get(gw, {}).get(dev, {}).keys()) if gw and dev else []
        pt = (
            self.point_select.value
            if preserve_existing and self.point_select.value in points
            else (points[0] if points else None)
        )
        self.point_select.set_options(points, value=pt)
        self._on_point_change(preserve_existing=preserve_existing)

    def _on_point_change(self, _e=None, preserve_existing: bool = False):
        pp = self.current_point_path()
        if pp is None:
            self.recurrence_select.set_options(RECURRENCES, value=RECURRENCES[0])
            self.signal_select.set_options([], value=[])
            return

        recs = available_recurrences(pp)
        rec = (
            self.recurrence_select.value
            if self.recurrence_select.value in recs
            else (recs[0] if recs else None)
        )
        self.recurrence_select.set_options(recs, value=rec)
        self._on_recurrence_change(preserve_existing=preserve_existing)

    def _on_recurrence_change(self, _e=None, preserve_existing: bool = False):
        pp = self.current_point_path()
        if pp is None:
            return
        sigs = get_available_signals(pp, self.recurrence_select.value or "daily")
        if preserve_existing and self.signal_select.value:
            kept = [s for s in self.signal_select.value if s in sigs]
            sel = kept if kept else (sigs[:2] if len(sigs) >= 2 else sigs)
        else:
            sel = sigs[:2] if len(sigs) >= 2 else sigs
        self.signal_select.set_options(sigs, value=sel)

    def _handle_timeframe_edit(self, _e=None):
        if not self._suppress_sync:
            self._on_timeframe_change(self)

    def _handle_plot_click(self):
        self.update_plot()
        self._on_plot_triggered(self)

    def get_timeframe_values(self) -> tuple[str, str, str, str]:
        return (
            self.start_date_input.value,
            self.start_time_input.value,
            self.end_date_input.value,
            self.end_time_input.value,
        )

    def set_timeframe_values(self, start_d: str, start_t: str, end_d: str, end_t: str):
        self._suppress_sync = True
        try:
            self.start_date_input.value = start_d
            self.start_time_input.value = start_t
            self.end_date_input.value = end_d
            self.end_time_input.value = end_t
        finally:
            self._suppress_sync = False

    def set_timeframe_enabled(self, enabled: bool):
        for inp in (
            self.start_date_input,
            self.start_time_input,
            self.end_date_input,
            self.end_time_input,
        ):
            inp.set_enabled(enabled)

    def set_header(self, index: int, can_remove: bool, sync_active: bool):
        self.title_label.set_text(f"Plot {index + 1}")
        self.remove_btn.set_enabled(can_remove)
        if not sync_active:
            self.sync_badge.set_text("")
        elif index == 0:
            self.sync_badge.set_text("(Timeframe source)")
        else:
            self.sync_badge.set_text("(Synced to Plot 1)")

    def export_single_csv(self):
        exports = build_device_csv_exports([self])
        if not exports:
            ui.notify("Plot data first before exporting CSV.", color="warning")
            return
        filename, csv_text = exports[0]
        ui.download.content(csv_text, filename=filename, media_type="text/csv")

    def export_single_png(self):
        subplots = build_matplotlib_png_payload([self])
        if not subplots:
            ui.notify("Plot data first before saving PNG.", color="warning")
            return
        dev_slug = _sanitize_filename("_".join(self.plotted_device)) if self.plotted_device else "plot"
        filename = f"{dev_slug}_{datetime.now():%Y%m%d_%H%M%S}.png"
        export_matplotlib_png_in_browser(subplots, filename)

    def update_plot(self, silent: bool = False):
        try:
            start_dt, end_dt = parse_datetime_bounds(
                self.start_date_input.value,
                self.start_time_input.value,
                self.end_date_input.value,
                self.end_time_input.value,
            )
        except ValueError as exc:
            if not silent:
                ui.notify(str(exc), color="negative")
            return

        pp = self.current_point_path()
        if pp is None:
            if not silent:
                ui.notify("No device / measurement point selected.", color="warning")
            return

        rec = self.recurrence_select.value or "daily"
        files = find_parquet_files(pp, rec, start_dt, end_dt)
        if not files:
            self.plotted_df = None
            self.chart.options["series"] = []
            self.chart.options["title"]["text"] = (
                f"{self.title_label.text}: No files in range ({start_dt:%Y-%m-%d %H:%M} → {end_dt:%Y-%m-%d %H:%M})"
            )
            self.chart.options["xAxis"] = {
                "type": "time",
                "min": start_dt.isoformat(),
                "max": end_dt.isoformat(),
            }
            self.chart.update()
            self.status_label.set_text("No parquet files found for the selected timeframe.")
            if not silent:
                ui.notify(
                    f"No parquet files found in {pp / rec} for the selected timeframe.",
                    color="warning",
                )
            return

        df = load_and_prepare_data(files, self.signal_select.value, start_dt, end_dt)
        if df.empty:
            self.plotted_df = None
            self.chart.options["series"] = []
            self.chart.options["title"]["text"] = (
                f"{self.title_label.text}: No samples in timeframe"
            )
            self.chart.options["xAxis"] = {
                "type": "time",
                "min": start_dt.isoformat(),
                "max": end_dt.isoformat(),
            }
            self.chart.update()
            self.status_label.set_text("No samples found inside the selected timeframe.")
            if not silent:
                ui.notify("No data loaded — check signal selection or timeframe.", color="warning")
            return

        series = [
            {
                "name": col,
                "type": "line",
                "showSymbol": False,
                "data": [
                    [ts.isoformat(), None if pd.isna(val) else float(val)]
                    for ts, val in zip(df.index, df[col])
                ],
            }
            for col in self.signal_select.value
        ]

        device_label = f"{self.gateway_select.value} / {self.device_select.value} / {self.point_select.value}"
        self.chart.options["title"]["text"] = (
            f"{self.title_label.text} · {device_label}  |  "
            f"{start_dt:%Y-%m-%d %H:%M} → {end_dt:%Y-%m-%d %H:%M}  ({len(files)} files)"
        )
        self.chart.options["xAxis"] = {
            "type": "time",
            "min": start_dt.isoformat(),
            "max": end_dt.isoformat(),
        }
        self.chart.options["series"] = series
        self.chart.update()

        self.has_plotted = True
        self.plotted_df = df
        self.plotted_device = (
            str(self.gateway_select.value),
            str(self.device_select.value),
            str(self.point_select.value),
        )
        self.plotted_timeframe = (start_dt, end_dt)

        self.status_label.set_text(
            f"Loaded {len(df):,} points from {len(files)} file(s) · {device_label} · {rec}"
        )


# ---------------------------------------------------------------------------
# GUI Page
# ---------------------------------------------------------------------------

@ui.page("/")
def main_page():
    tree_state = {"tree": discover_tree(DATA_DIR)}
    panels: list[PlotPanel] = []

    ui.label("SEGuRo Measurement Visualizer").classes("text-2xl font-bold mb-2")

    def sync_all_to_first(replot_synced: bool = False):
        if not panels:
            return
        sync_active = sync_switch.value
        master = panels[0]
        tf = master.get_timeframe_values()

        for i, panel in enumerate(panels):
            panel.set_header(i, can_remove=len(panels) > 1, sync_active=sync_active)
            if i == 0:
                panel.set_timeframe_enabled(True)
            else:
                panel.set_timeframe_enabled(not sync_active)
                if sync_active:
                    panel.set_timeframe_values(*tf)
                    if replot_synced and panel.has_plotted:
                        panel.update_plot(silent=True)

    def on_panel_timeframe_change(sender: PlotPanel):
        if sync_switch.value and panels and sender is panels[0]:
            sync_all_to_first(replot_synced=False)

    def on_panel_plot_triggered(sender: PlotPanel):
        if sync_switch.value and panels and sender is panels[0]:
            sync_all_to_first(replot_synced=True)

    def add_plot():
        with plots_container:
            panel = PlotPanel(
                get_tree=lambda: tree_state["tree"],
                on_timeframe_change=on_panel_timeframe_change,
                on_plot_triggered=on_panel_plot_triggered,
                on_remove=remove_plot,
            )
        panels.append(panel)
        sync_all_to_first(replot_synced=False)

    def remove_plot(panel: PlotPanel):
        if len(panels) <= 1 or panel not in panels:
            return
        panels.remove(panel)
        panel.card.delete()
        sync_all_to_first(replot_synced=False)

    def plot_all():
        if sync_switch.value:
            sync_all_to_first(replot_synced=False)
        for panel in panels:
            panel.update_plot()

    def export_all_csv():
        exports = build_device_csv_exports(panels)
        if not exports:
            ui.notify("No plotted data to export. Plot at least one device first.", color="warning")
            return
        for filename, csv_text in exports:
            ui.download.content(csv_text, filename=filename, media_type="text/csv")
        ui.notify(f"Exported {len(exports)} CSV file(s) (one per device).", color="positive")

    def export_all_png():
        subplots = build_matplotlib_png_payload(panels)
        if not subplots:
            ui.notify("No plotted data to save. Plot at least one device first.", color="warning")
            return
        filename = f"seguro_plots_{datetime.now():%Y%m%d_%H%M%S}.png"
        export_matplotlib_png_in_browser(subplots, filename)

    def refresh_devices():
        tree_state["tree"] = discover_tree(DATA_DIR)
        for panel in panels:
            panel.refresh_device_options()
        ui.notify(f"Discovered {len(tree_state['tree'])} gateway(s).", color="positive")

    def toggle_grid():
        if grid_switch.value:
            plots_container.classes(replace="w-full grid grid-cols-1 xl:grid-cols-2 gap-4")
        else:
            plots_container.classes(replace="w-full flex flex-col gap-4")

    # Top control bar
    with ui.card().classes("w-full p-3 mb-4"):
        with ui.row().classes("w-full items-center justify-between flex-wrap gap-4"):
            with ui.row().classes("items-center gap-3 flex-wrap"):
                ui.button("Add Plot", icon="add", on_click=add_plot).classes(
                    "bg-blue-600 text-white"
                )
                ui.button("Plot All", icon="play_arrow", on_click=plot_all).props("outline")
                ui.button("Export CSV", icon="download", on_click=export_all_csv).props("outline")
                ui.button("Save PNG", icon="image", on_click=export_all_png).props("outline")
                ui.button("Refresh Devices", icon="refresh", on_click=refresh_devices).props("flat")

            with ui.row().classes("items-center gap-6 flex-wrap"):
                sync_switch = ui.switch(
                    "Sync timeframe to Plot 1",
                    value=False,
                    on_change=lambda: sync_all_to_first(replot_synced=sync_switch.value),
                )
                grid_switch = ui.switch(
                    "2-column layout",
                    value=False,
                    on_change=toggle_grid,
                )

    plots_container = ui.column().classes("w-full flex flex-col gap-4")

    # Start with one plot panel by default
    add_plot()



def main():
    ui.run(
        host=os.getenv("HOST", "0.0.0.0"),
        port=int(os.getenv("PORT", "8085")),
        title="SEGuRo Parquet Plotter",
        reload=False,
        show=False,
    )

if __name__ in {"__main__", "__mp_main__"}:
    main()
