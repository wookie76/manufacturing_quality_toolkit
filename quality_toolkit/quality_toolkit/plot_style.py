"""Plotly style helpers with report-first layout defaults."""
from __future__ import annotations

from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
from loguru import logger

from .config import CapabilityResult
from .constants import (
    CONTROL_LIMIT_LINE,
    CONTROL_MEAN_LINE,
    HIGHLIGHT_BAR,
    ICEFIRE_COLORS,
    LONG_AXIS_LABEL_CHARS,
    NEUTRAL_BAR_LIGHT,
    PARETO_HORIZONTAL_LABEL_THRESHOLD,
    PLOT_ATTRIBUTION,
    PLOT_AXIS_LINE_COLOR,
    PLOT_FONT_FAMILY,
    PLOT_GRID_COLOR,
    PLOT_HEIGHT,
    PLOT_TEMPLATE,
    PLOT_WIDTH,
    REFERENCE_LINE,
    SPEC_HIGH_LINE,
    SPEC_LOW_LINE,
)
from .io_utils import ensure_output_dir, normalize_text

HTML_ONLY = False


def set_html_only(value: bool) -> None:
    """Set global static-export behavior for current CLI process."""
    global HTML_ONLY
    HTML_ONLY = value


def humanize_label(value: str) -> str:
    """Convert internal column names into chart-friendly labels."""
    overrides = {
        "ncmr_no": "NCMR Number",
        "issue_date": "Issue Date",
        "freq": "Frequency",
        "part_no": "Part Number",
        "qty": "Nonconforming Quantity",
        "department": "Department",
        "disposition": "Disposition",
        "discrepancy_location": "Discrepancy Location",
        "discrepancy_categories": "Discrepancy Category",
        "measurement": "Measurement",
        "machine": "Machine",
        "line": "Line",
        "operator": "Operator",
        "qty_per_event": "Qty per Event",
    }
    key = str(value).strip().removesuffix("_clean").removesuffix("_raw")
    return overrides.get(key, key.replace("_", " ").title())


def shorten_label(value: object, max_chars: int = LONG_AXIS_LABEL_CHARS) -> str:
    text = normalize_text(value) or "(blank)"
    return text if len(text) <= max_chars else f"{text[: max_chars - 1]}…"


def needs_horizontal_pareto(labels: pd.Series, threshold: int = PARETO_HORIZONTAL_LABEL_THRESHOLD) -> bool:
    if labels.empty:
        return False
    safe_labels = labels.map(lambda value: normalize_text(value) or "(blank)")
    max_len = int(safe_labels.map(len).max())
    return max_len > threshold or len(labels) > 10


def ranked_bar_colors(length: int) -> list[str]:
    if length <= 0:
        return []
    return [HIGHLIGHT_BAR] + [NEUTRAL_BAR_LIGHT] * (length - 1)


def figure_layout(title: str, subtitle: str, x_title: str, y_title: str) -> dict:
    """Shared 16:9 report layout using clear visual hierarchy.

    Cartography/graphic design rules applied:
    - strong title hierarchy
    - muted gridlines
    - direct axis labels
    - consistent margins
    - no decorative chart junk
    """
    return {
        "template": PLOT_TEMPLATE,
        "width": PLOT_WIDTH,
        "height": PLOT_HEIGHT,
        "colorway": ICEFIRE_COLORS,
        "paper_bgcolor": "white",
        "plot_bgcolor": "white",
        "title": {
            "text": f"<b>{title}</b><br><sup>{subtitle}</sup>",
            "x": 0.02,
            "xanchor": "left",
            "font": {"size": 25, "family": PLOT_FONT_FAMILY, "color": "#0F172A"},
        },
        "font": {"family": PLOT_FONT_FAMILY, "size": 15, "color": "#0F172A"},
        "xaxis": {
            "title": {"text": x_title, "font": {"size": 16}},
            "showgrid": True,
            "gridcolor": PLOT_GRID_COLOR,
            "zeroline": False,
            "showline": True,
            "linecolor": PLOT_AXIS_LINE_COLOR,
            "ticks": "outside",
        },
        "yaxis": {
            "title": {"text": y_title, "font": {"size": 16}},
            "showgrid": True,
            "gridcolor": PLOT_GRID_COLOR,
            "zeroline": False,
            "showline": True,
            "linecolor": PLOT_AXIS_LINE_COLOR,
            "ticks": "outside",
        },
        "legend": {
            "orientation": "h",
            "yanchor": "bottom",
            "y": 1.02,
            "xanchor": "right",
            "x": 1.0,
            "bgcolor": "rgba(255,255,255,0.80)",
        },
        "hovermode": "closest",
        "margin": {"l": 120, "r": 110, "t": 145, "b": 130},
    }


def add_attribution(fig: go.Figure) -> None:
    fig.add_annotation(
        text=PLOT_ATTRIBUTION,
        xref="paper",
        yref="paper",
        x=0,
        y=-0.18,
        showarrow=False,
        xanchor="left",
        yanchor="bottom",
        font={"size": 12, "color": "rgba(15,23,42,0.58)"},
    )


def add_layout_note(fig: go.Figure, text: str, y: float = 1.08) -> None:
    """Add a small, non-dominant explanatory note above plot area."""
    fig.add_annotation(
        text=text,
        xref="paper",
        yref="paper",
        x=0.01,
        y=y,
        showarrow=False,
        xanchor="left",
        yanchor="bottom",
        align="left",
        font={"size": 14, "color": "#334155"},
        bgcolor="rgba(248,250,252,0.94)",
        bordercolor="rgba(15,23,42,0.16)",
        borderwidth=1,
        borderpad=5,
    )


def save_plotly_figure(fig: go.Figure, output_stem: Path) -> None:
    add_attribution(fig)
    ensure_output_dir(output_stem.parent)
    html_path = output_stem.with_suffix(".html")
    fig.write_html(html_path, include_plotlyjs="cdn", full_html=True)
    logger.info("Plotly HTML written: {}", html_path)
    if HTML_ONLY:
        logger.info("HTML-only mode: skipped PNG export for {}", output_stem.with_suffix(".png").name)
        return
    try:
        png_path = output_stem.with_suffix(".png")
        fig.write_image(png_path, scale=2)
        logger.info("Plotly PNG written: {}", png_path)
    except (ValueError, RuntimeError, ImportError) as exc:
        logger.warning("Skipped PNG export for {}: {!r}", output_stem.with_suffix(".png").name, exc)


def add_spec_vlines(fig: go.Figure, result: CapabilityResult) -> None:
    for x_value, label, color, dash in zip(
        [result.lsl, result.usl, result.mean],
        ["LSL", "USL", "Mean"],
        [SPEC_LOW_LINE, SPEC_HIGH_LINE, CONTROL_MEAN_LINE],
        ["dash", "dash", "solid"],
        strict=True,
    ):
        fig.add_vline(
            x=x_value,
            line_width=3,
            line_dash=dash,
            line_color=color,
            annotation_text=label,
            annotation_position="top",
            annotation_font_size=14,
            annotation_font_color=color,
        )


def add_control_hlines(fig: go.Figure, center: float, ucl: float, lcl: float) -> None:
    for y_value, label, color, dash in zip(
        [center, ucl, lcl],
        ["Mean", "+3σ", "-3σ"],
        [CONTROL_MEAN_LINE, CONTROL_LIMIT_LINE, CONTROL_LIMIT_LINE],
        ["solid", "dash", "dash"],
        strict=True,
    ):
        fig.add_hline(
            y=y_value,
            line_color=color,
            line_dash=dash,
            line_width=3,
            annotation_text=label,
            annotation_position="right",
            annotation_font_size=14,
            annotation_font_color=color,
        )


def add_pareto_80_rule(fig: go.Figure) -> None:
    fig.add_hline(
        y=0.80,
        line_color=REFERENCE_LINE,
        line_dash="dot",
        line_width=2,
        annotation_text="80% rule",
        annotation_position="right",
        annotation_font_size=13,
        yref="y2",
    )
