"""Cp/Cpk process capability."""
from __future__ import annotations

from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from loguru import logger
from rich.console import Console
from rich.table import Table

from .config import CapabilityConfig, CapabilityResult, SpecLimits
from .constants import ICEFIRE_COLORS, NEUTRAL_BAR, SPEC_HIGH_LINE, SPEC_LOW_LINE
from .io_utils import ensure_output_dir, read_table, safe_rate, write_csv_and_optional_parquet, write_json
from .plot_style import add_control_hlines, add_spec_vlines, figure_layout, humanize_label, save_plotly_figure

console = Console()


def clean_measurements(df: pd.DataFrame, column: str) -> pd.Series:
    if column not in df.columns:
        raise ValueError(f"Column not found: {column}")
    values = pd.to_numeric(df[column], errors="coerce").dropna()
    if values.empty:
        raise ValueError(f"No numeric measurements found in column: {column}")
    return values


def classify_capability(cp: float, cpk: float) -> tuple[str, str, str]:
    if not np.isfinite(cp) or not np.isfinite(cpk):
        return "Invalid", "Cannot classify capability. Check sample size and standard deviation.", "Capability math invalid."
    if cpk < 1.0:
        return "Not capable", "Contain output. Investigate centering, tooling, and measurement system.", "Variation looks acceptable if Cp is high, but process mean may be off-center."
    if cpk < 1.33:
        return "Marginal", "Improve centering or reduce variation before scaling production.", "Capability is marginal."
    if cpk < 1.67:
        return "Capable", "Continue SPC monitoring and maintain reaction plan.", "Process appears capable if assumptions hold."
    return "Strong", "Maintain controls; process has strong short-term capability.", "Process appears robust if assumptions hold."


def capability_warnings(values: pd.Series, specs: SpecLimits, min_n: int) -> list[str]:
    warnings = []
    if len(values) < min_n:
        warnings.append(f"n={len(values)} below recommended gate n>={min_n}")
    if values.std(ddof=1) <= 0:
        warnings.append("zero or invalid standard deviation")
    if values.min() < specs.lsl or values.max() > specs.usl:
        warnings.append("observed nonconforming measurements")
    warnings.append("Cp/Cpk assumes representative, stable process and acceptable measurement system")
    return warnings


def calculate_capability(values: pd.Series, specs: SpecLimits, min_n: int = 50) -> CapabilityResult:
    count, mean, median = int(values.count()), float(values.mean()), float(values.median())
    std_dev, minimum, maximum = float(values.std(ddof=1)), float(values.min()), float(values.max())
    spec_width = specs.usl - specs.lsl
    if std_dev <= 0 or not np.isfinite(std_dev):
        cp = cpu = cpl = cpk = float("nan")
        process_width = 0.0
    else:
        process_width = 6.0 * std_dev
        cp = spec_width / process_width
        cpu = (specs.usl - mean) / (3.0 * std_dev)
        cpl = (mean - specs.lsl) / (3.0 * std_dev)
        cpk = min(cpu, cpl)
    pass_mask = (values >= specs.lsl) & (values <= specs.usl)
    pass_count = int(pass_mask.sum())
    fail_count = count - pass_count
    fail_rate = safe_rate(fail_count, count)
    status, recommendation, diagnosis = classify_capability(cp, cpk)
    return CapabilityResult(count, mean, median, std_dev, minimum, maximum, specs.lsl, specs.usl, spec_width, process_width, cp, cpu, cpl, cpk, pass_count, fail_count, fail_rate, fail_rate * 1_000_000, status, recommendation, diagnosis, "; ".join(capability_warnings(values, specs, min_n)))


def render_capability_table(result: CapabilityResult) -> None:
    table = Table(title="Process Capability Summary", show_lines=True)
    table.add_column("Metric", style="bold cyan")
    table.add_column("Value", justify="right")
    for metric, value in {"n": result.count, "Mean": f"{result.mean:.6f}", "Std Dev": f"{result.std_dev:.6f}", "Cp": f"{result.cp:.3f}", "CPU": f"{result.cpu:.3f}", "CPL": f"{result.cpl:.3f}", "Cpk": f"{result.cpk:.3f}", "Pass": result.pass_count, "Fail": result.fail_count, "Fail Rate": f"{result.fail_rate:.2%}", "PPM Defective": f"{result.ppm_defective:,.0f}", "Status": result.status}.items():
        table.add_row(metric, str(value))
    console.print(table)
    console.print(f"[bold]Diagnosis:[/bold] {result.diagnosis}")
    console.print(f"[bold]Recommendation:[/bold] {result.recommendation}")
    console.print(f"[yellow]Assumption warnings:[/yellow] {result.warnings}")


def plot_histogram(values: pd.Series, result: CapabilityResult, output_stem: Path) -> None:
    fig = go.Figure(go.Histogram(x=values, nbinsx=35, name="Measurements", marker={"color": ICEFIRE_COLORS[7], "line": {"color": "white", "width": 0.8}}, opacity=0.92))
    fig.update_layout(**figure_layout("Measurement Distribution vs Specification Limits", f"n={result.count:,} | Cp={result.cp:.3f} | Cpk={result.cpk:.3f} | Fail rate={result.fail_rate:.2%}", "Measurement", "Count"), bargap=0.03, showlegend=False)
    add_spec_vlines(fig, result)
    save_plotly_figure(fig, output_stem)


def plot_control_chart(values: pd.Series, output_stem: Path) -> None:
    ordered = values.reset_index(drop=True)
    center, sigma = ordered.mean(), ordered.std(ddof=1)
    ucl, lcl = center + 3 * sigma, center - 3 * sigma
    x_values = np.arange(1, len(ordered) + 1)
    fig = go.Figure(go.Scatter(x=x_values, y=ordered, mode="lines", name="Measurement", line={"color": NEUTRAL_BAR, "width": 1.5}, opacity=0.82))
    fig.update_layout(**figure_layout("Individuals Chart for Process Stability Screening", "Stability screen only; formal SPC rules can be layered later", "Observation Order", "Measurement"))
    add_control_hlines(fig, center, ucl, lcl)
    save_plotly_figure(fig, output_stem)


def plot_group_boxplot(df: pd.DataFrame, group_by: str, column: str, specs: SpecLimits, output_stem: Path) -> None:
    plot_df = df[[group_by, column]].copy()
    plot_df[column] = pd.to_numeric(plot_df[column], errors="coerce")
    plot_df = plot_df.dropna(subset=[column])
    fig = go.Figure()
    for idx, (group, group_df) in enumerate(plot_df.groupby(group_by, dropna=False)):
        fig.add_trace(go.Box(y=group_df[column], name=str(group), boxmean=True, marker={"color": ICEFIRE_COLORS[idx % len(ICEFIRE_COLORS)]}))
    fig.update_layout(**figure_layout(f"Measurement Distribution by {humanize_label(group_by)}", "Boxplot exposes hidden machine, line, or operator shifts", humanize_label(group_by), humanize_label(column)), showlegend=False)
    fig.add_hline(y=specs.lsl, line_color=SPEC_LOW_LINE, line_dash="dash", annotation_text="LSL")
    fig.add_hline(y=specs.usl, line_color=SPEC_HIGH_LINE, line_dash="dash", annotation_text="USL")
    save_plotly_figure(fig, output_stem)


def analyze_capability(config: CapabilityConfig) -> CapabilityResult:
    ensure_output_dir(config.output_dir)
    specs = SpecLimits(lsl=config.lsl, usl=config.usl)
    df = read_table(config.input_path)
    values = clean_measurements(df, config.column)
    result = calculate_capability(values, specs, config.min_n)
    render_capability_table(result)
    write_csv_and_optional_parquet(pd.DataFrame([asdict(result)]), config.output_dir / "cpk_summary.csv", config.export_parquet)
    write_json(config.output_dir / "cpk_summary.json", asdict(result))
    plot_histogram(values, result, config.output_dir / "histogram_spec_limits")
    plot_control_chart(values, config.output_dir / "individuals_chart")
    if config.group_by and config.group_by in df.columns:
        plot_group_boxplot(df, config.group_by, config.column, specs, config.output_dir / f"boxplot_by_{config.group_by}")
    logger.success("Capability outputs written to {}", config.output_dir)
    return result
