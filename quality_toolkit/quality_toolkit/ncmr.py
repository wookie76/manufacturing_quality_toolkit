"""NCMR Pareto and trend analysis."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from loguru import logger
from rich.console import Console
from rich.table import Table

from .constants import (
    ICEFIRE_COLORS,
    NEUTRAL_BAR,
    PARETO_OTHER_LABEL,
    PARETO_TOP_N,
    SHORT_AXIS_LABEL_CHARS,
)
from .enums import ChartMode
from .io_utils import (
    ensure_output_dir,
    normalize_text,
    read_table,
    safe_rate,
    write_csv_and_optional_parquet,
    write_json,
)
from .ncmr_cleaning import add_clean_report_columns, preferred_report_column
from .plot_style import (
    add_pareto_80_rule,
    figure_layout,
    humanize_label,
    needs_horizontal_pareto,
    ranked_bar_colors,
    save_plotly_figure,
    shorten_label,
)

console = Console()
REQUIRED_NCMR_COLUMNS = {
    "ncmr_no",
    "issue_date",
    "freq",
    "part_no",
    "qty",
    "department",
    "disposition",
    "discrepancy_location",
    "discrepancy_categories",
}
PARETO_SPECS = {
    "department": "pareto_by_department.csv",
    "discrepancy_categories": "pareto_by_category.csv",
    "disposition": "pareto_by_disposition.csv",
    "discrepancy_location": "pareto_by_location.csv",
}
CHARTABLE_COLUMNS = [
    "department",
    "disposition",
    "discrepancy_location",
    "discrepancy_categories",
]


def add_qty_pareto(df: pd.DataFrame, column: str) -> pd.DataFrame:
    if column not in df.columns:
        raise ValueError(f"Column not found for Pareto: {column}")
    work = df.copy()
    work[column] = work[column].map(lambda value: normalize_text(value) or "(blank)")
    grouped = _pareto_aggregate(work, column)
    return _add_pareto_shares(grouped)


def _pareto_aggregate(df: pd.DataFrame, column: str) -> pd.DataFrame:
    return (
        df.groupby(column, dropna=False)
        .agg(
            event_count=("ncmr_no", "count"),
            total_qty=("qty", "sum"),
            scrap_events=("disposition", lambda values: int((values == "Scrap").sum())),
        )
        .reset_index()
        .sort_values(["total_qty", "event_count"], ascending=False)
    )


def _add_pareto_shares(df: pd.DataFrame) -> pd.DataFrame:
    total = df["total_qty"].sum()
    out = df.copy()
    out["qty_share"] = out["total_qty"] / total if total else 0.0
    out["cum_qty_share"] = out["qty_share"].cumsum()
    return out


def collapse_top_n_with_other(
    df: pd.DataFrame, label_col: str, top_n: int = PARETO_TOP_N
) -> pd.DataFrame:
    if df.empty or len(df) <= top_n:
        return _add_pareto_shares(df.copy())
    top = df.head(top_n).copy()
    tail = df.iloc[top_n:].copy()
    other = _other_pareto_row(tail, label_col)
    return _add_pareto_shares(pd.concat([top, pd.DataFrame([other])], ignore_index=True))


def _other_pareto_row(tail: pd.DataFrame, label_col: str) -> dict[str, object]:
    return {
        label_col: PARETO_OTHER_LABEL,
        "event_count": int(tail["event_count"].sum()),
        "total_qty": float(tail["total_qty"].sum()),
        "scrap_events": int(tail["scrap_events"].sum()),
    }


def prepare_pareto_plot_df(df: pd.DataFrame, label_col: str) -> pd.DataFrame:
    top_df = collapse_top_n_with_other(df, label_col).copy()
    top_df["full_label"] = top_df[label_col].map(
        lambda value: normalize_text(value) or "(blank)"
    )
    top_df["share_label"] = top_df.apply(
        lambda row: f"{row['total_qty']:,.0f} | {row['qty_share']:.1%}",
        axis=1,
    )
    return top_df


def render_ncmr_table(summary: dict[str, object]) -> None:
    table = Table(title="NCMR Quality Summary", show_lines=True)
    table.add_column("Metric", style="bold cyan")
    table.add_column("Value", justify="right")
    for key, value in summary.items():
        table.add_row(key, str(value))
    console.print(table)


def _top_driver_text(top_df: pd.DataFrame) -> str:
    """Return compact report callout text for the dominant Pareto driver."""
    if top_df.empty:
        return ""
    row = top_df.iloc[0]
    label = shorten_label(row["full_label"], 34)
    return f"<b>Top driver</b><br>{label} · {row['total_qty']:,.0f} qty · {row['qty_share']:.1%}"


def _add_top_driver_callout(fig: go.Figure, text: str) -> None:
    """Place compact callout inside upper-right plot area, away from title/subtitle."""
    if not text:
        return
    fig.add_annotation(
        text=text,
        xref="paper",
        yref="paper",
        x=0.985,
        y=0.965,
        showarrow=False,
        xanchor="right",
        yanchor="top",
        align="left",
        font={"size": 13, "color": "#0F172A"},
        bgcolor="rgba(248,250,252,0.92)",
        bordercolor="rgba(15,23,42,0.18)",
        borderwidth=1,
        borderpad=6,
    )


def plot_horizontal_ranked_bars(
    top_df: pd.DataFrame,
    label_col: str,
    output_stem: Path,
    title: str,
    chart_mode: ChartMode,
) -> None:
    plot_df = _horizontal_plot_frame(top_df)
    fig = go.Figure(_horizontal_bar_trace(plot_df, len(top_df)))
    layout = figure_layout(
        title,
        f"{chart_mode.value.title()} reporting view: Top {PARETO_TOP_N} + Other; full labels in hover",
        "Total Nonconforming Quantity",
        humanize_label(label_col),
    )
    layout["margin"] = {"l": 330, "r": 160, "t": 165, "b": 130}
    fig.update_layout(**layout, showlegend=False)
    fig.update_xaxes(rangemode="tozero")
    _add_top_driver_callout(fig, _top_driver_text(top_df))
    save_plotly_figure(fig, output_stem)


def _horizontal_plot_frame(top_df: pd.DataFrame) -> pd.DataFrame:
    plot_df = top_df.iloc[::-1].copy()
    plot_df["display_label"] = plot_df["full_label"].map(lambda text: shorten_label(text, 42))
    return plot_df


def _horizontal_bar_trace(plot_df: pd.DataFrame, original_len: int) -> go.Bar:
    colors = ranked_bar_colors(original_len)
    return go.Bar(
        y=plot_df["display_label"],
        x=plot_df["total_qty"],
        orientation="h",
        name="Nonconforming Qty",
        marker={"color": list(reversed(colors)), "line": {"color": "white", "width": 0.8}},
        text=plot_df["share_label"],
        textposition="outside",
        customdata=_pareto_customdata(plot_df),
        hovertemplate=_horizontal_hover_template(),
    )


def _pareto_customdata(df: pd.DataFrame) -> np.ndarray:
    return np.stack(
        [df["full_label"], df["event_count"], df["qty_share"], df["cum_qty_share"]],
        axis=-1,
    )


def _horizontal_hover_template() -> str:
    return (
        "%{customdata[0]}<br>Qty=%{x:,}<br>Share=%{customdata[2]:.1%}<br>"
        "Events=%{customdata[1]:,}<br>Cumulative share=%{customdata[3]:.1%}<extra></extra>"
    )


def plot_vertical_pareto(
    top_df: pd.DataFrame,
    label_col: str,
    output_stem: Path,
    title: str,
    chart_mode: ChartMode,
) -> None:
    plot_df = _vertical_plot_frame(top_df)
    fig = go.Figure()
    fig.add_trace(_vertical_bar_trace(plot_df, len(top_df)))
    fig.add_trace(_cumulative_share_trace(plot_df))
    fig.update_layout(
        **_vertical_pareto_layout(title, label_col, chart_mode),
        yaxis2=_cumulative_axis_layout(),
    )
    fig.update_xaxes(tickangle=-20)
    add_pareto_80_rule(fig)
    _add_top_driver_callout(fig, _top_driver_text(top_df))
    save_plotly_figure(fig, output_stem)


def _vertical_plot_frame(top_df: pd.DataFrame) -> pd.DataFrame:
    plot_df = top_df.copy()
    plot_df["display_label"] = plot_df["full_label"].map(
        lambda text: shorten_label(text, SHORT_AXIS_LABEL_CHARS)
    )
    return plot_df


def _vertical_bar_trace(plot_df: pd.DataFrame, original_len: int) -> go.Bar:
    return go.Bar(
        x=plot_df["display_label"],
        y=plot_df["total_qty"],
        name="Nonconforming Qty",
        marker={"color": ranked_bar_colors(original_len), "line": {"color": "white", "width": 0.8}},
        text=plot_df["share_label"],
        textposition="outside",
        customdata=_pareto_customdata(plot_df),
        hovertemplate=(
            "%{customdata[0]}<br>Qty=%{y:,}<br>Share=%{customdata[2]:.1%}<br>"
            "Events=%{customdata[1]:,}<extra></extra>"
        ),
    )


def _cumulative_share_trace(plot_df: pd.DataFrame) -> go.Scatter:
    return go.Scatter(
        x=plot_df["display_label"],
        y=plot_df["cum_qty_share"],
        name="Cumulative Qty Share",
        mode="lines+markers",
        yaxis="y2",
        line={"color": ICEFIRE_COLORS[10], "width": 4},
    )


def _vertical_pareto_layout(title: str, label_col: str, chart_mode: ChartMode) -> dict:
    return figure_layout(
        title,
        f"{chart_mode.value.title()} reporting view: Top {PARETO_TOP_N} + Other; top driver highlighted",
        humanize_label(label_col),
        "Total Nonconforming Quantity",
    )


def _cumulative_axis_layout() -> dict[str, object]:
    return {
        "title": "Cumulative Qty Share",
        "overlaying": "y",
        "side": "right",
        "range": [0, 1.05],
        "tickformat": ".0%",
        "showgrid": False,
    }


def plot_pareto(
    df: pd.DataFrame,
    label_col: str,
    output_stem: Path,
    title: str,
    chart_mode: ChartMode = ChartMode.CLEAN,
) -> None:
    top_df = prepare_pareto_plot_df(df, label_col)
    if top_df.empty:
        return
    if needs_horizontal_pareto(top_df["full_label"]):
        plot_horizontal_ranked_bars(top_df, label_col, output_stem, title, chart_mode)
    else:
        plot_vertical_pareto(top_df, label_col, output_stem, title, chart_mode)


def plot_monthly_trend(monthly: pd.DataFrame, output_stem: Path) -> None:
    if monthly.empty:
        return
    fig = go.Figure()
    fig.add_trace(_monthly_events_trace(monthly))
    fig.add_trace(_monthly_qty_trace(monthly))
    fig.update_layout(
        **figure_layout(
            "Monthly NCMR Trend",
            "Bars = event count; line = nonconforming quantity. Separate axes: read direction, not magnitude comparison.",
            "Month",
            "Event Count",
        ),
        yaxis2={
            "title": "Nonconforming Quantity",
            "overlaying": "y",
            "side": "right",
            "showgrid": False,
            "showline": True,
            "linecolor": "rgba(15,23,42,0.35)",
        },
    )
    save_plotly_figure(fig, output_stem)


def _monthly_events_trace(monthly: pd.DataFrame) -> go.Bar:
    return go.Bar(
        x=monthly["month"],
        y=monthly["events"],
        name="Events",
        marker={"color": NEUTRAL_BAR},
        text=monthly["events"],
        textposition="outside",
        hovertemplate="Month=%{x}<br>Events=%{y:,}<extra></extra>",
    )


def _monthly_qty_trace(monthly: pd.DataFrame) -> go.Scatter:
    return go.Scatter(
        x=monthly["month"],
        y=monthly["qty"],
        name="Qty",
        yaxis="y2",
        mode="lines+markers+text",
        text=monthly["qty"].map(lambda value: f"{value:,.0f}"),
        textposition="top center",
        line={"color": ICEFIRE_COLORS[10], "width": 4},
        hovertemplate="Month=%{x}<br>Qty=%{y:,}<extra></extra>",
    )


def plot_monthly_qty_per_event(monthly: pd.DataFrame, output_stem: Path) -> None:
    if monthly.empty or "qty_per_event" not in monthly.columns:
        return
    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            x=monthly["month"],
            y=monthly["qty_per_event"],
            name="Qty per Event",
            marker={"color": ICEFIRE_COLORS[3], "line": {"color": "white", "width": 0.8}},
            text=monthly["qty_per_event"].map(lambda value: f"{value:.1f}"),
            textposition="outside",
            hovertemplate="Month=%{x}<br>Qty/Event=%{y:.2f}<extra></extra>",
        )
    )
    fig.update_layout(
        **figure_layout(
            "Monthly NCMR Severity Proxy",
            "Average nonconforming quantity per event. Separates event volume from event size.",
            "Month",
            "Qty per Event",
        ),
        showlegend=False,
    )
    save_plotly_figure(fig, output_stem)


def _select(df: pd.DataFrame, base: str, mode: ChartMode) -> str:
    column = preferred_report_column(df, base, mode)
    if column not in df.columns:
        raise ValueError(f"Column not found for charting: {column}")
    return column


def analyze_ncmr(
    input_path: Path,
    output_dir: Path,
    export_parquet: bool = True,
    chart_mode: ChartMode = ChartMode.CLEAN,
) -> None:
    ensure_output_dir(output_dir)
    raw = read_table(input_path)
    _validate_ncmr_schema(raw)
    df = _prepare_analysis_frame(raw, chart_mode)
    summary = _build_ncmr_summary(df, chart_mode)
    render_ncmr_table(summary)
    write_json(output_dir / "ncmr_summary.json", summary)
    _export_pareto_reports(df, output_dir, export_parquet, chart_mode)
    _export_monthly_reports(df, output_dir, export_parquet)
    logger.success("NCMR outputs written to {}", output_dir)


def _validate_ncmr_schema(df: pd.DataFrame) -> None:
    missing = REQUIRED_NCMR_COLUMNS.difference(df.columns)
    if missing:
        raise ValueError(f"Missing required NCMR columns: {sorted(missing)}")


def _prepare_analysis_frame(raw: pd.DataFrame, chart_mode: ChartMode) -> pd.DataFrame:
    df = add_clean_report_columns(raw) if chart_mode == ChartMode.CLEAN else raw.copy()
    df["qty"] = _clean_qty_series(df["qty"])
    df["issue_date"] = pd.to_datetime(df["issue_date"], errors="coerce")
    for column in CHARTABLE_COLUMNS:
        df[column] = df[column].map(lambda value: normalize_text(value) or "(blank)")
    return df


def _clean_qty_series(series: pd.Series) -> pd.Series:
    qty_text = series.astype("string").str.extract(r"(\d+(?:\.\d+)?)", expand=False)
    return pd.to_numeric(qty_text, errors="coerce").fillna(0).clip(lower=0)


def _build_ncmr_summary(df: pd.DataFrame, chart_mode: ChartMode) -> dict[str, object]:
    disposition = _select(df, "disposition", chart_mode)
    department = _select(df, "department", chart_mode)
    category = _select(df, "discrepancy_categories", chart_mode)
    scrap_mask = df[disposition].map(lambda value: normalize_text(value) == "Scrap")
    repeat_mask = df["freq"].map(lambda value: normalize_text(value) == "Repeat")
    return {
        "chart_mode": chart_mode.value,
        "events": int(len(df)),
        "unique_parts": int(df["part_no"].nunique(dropna=True)),
        "total_nonconforming_qty": int(df["qty"].sum()),
        "scrap_events": int(scrap_mask.sum()),
        "scrap_event_rate": f"{safe_rate(scrap_mask.sum(), len(df)):.2%}",
        "repeat_event_rate": f"{safe_rate(repeat_mask.sum(), len(df)):.2%}",
        "top_department": _mode_or_blank(df[department]),
        "top_category": _mode_or_blank(df[category]),
    }


def _mode_or_blank(series: pd.Series) -> str:
    mode = series.mode()
    if mode.empty:
        return ""
    return normalize_text(mode.iloc[0])


def _export_pareto_reports(
    df: pd.DataFrame, output_dir: Path, export_parquet: bool, chart_mode: ChartMode
) -> None:
    for base_column, filename in PARETO_SPECS.items():
        chart_column = _select(df, base_column, chart_mode)
        pareto = add_qty_pareto(df, chart_column)
        output_csv = output_dir / filename
        write_csv_and_optional_parquet(pareto, output_csv, export_parquet)
        plot_pareto(
            pareto,
            chart_column,
            output_dir / filename.replace(".csv", ""),
            _pareto_title(base_column, chart_mode),
            chart_mode,
        )


def _pareto_title(base_column: str, chart_mode: ChartMode) -> str:
    prefix = "Raw NCMR" if chart_mode == ChartMode.RAW else "NCMR"
    return f"{prefix} Pareto by {humanize_label(base_column)}"


def _export_monthly_reports(df: pd.DataFrame, output_dir: Path, export_parquet: bool) -> None:
    monthly = _monthly_summary(df)
    write_csv_and_optional_parquet(monthly, output_dir / "monthly_ncmr_trend.csv", export_parquet)
    plot_monthly_trend(monthly, output_dir / "monthly_ncmr_trend")
    plot_monthly_qty_per_event(monthly, output_dir / "monthly_qty_per_event")


def _monthly_summary(df: pd.DataFrame) -> pd.DataFrame:
    monthly = (
        df.dropna(subset=["issue_date"])
        .assign(month=lambda frame: frame["issue_date"].dt.to_period("M").astype(str))
        .groupby("month")
        .agg(events=("ncmr_no", "count"), qty=("qty", "sum"))
        .reset_index()
    )
    monthly["qty_per_event"] = monthly["qty"] / monthly["events"].replace(0, np.nan)
    return monthly
