"""Guardrailed NCMR cluster EDA over grouped features only.

Clustering is presentation-supporting EDA. It does not prove root cause.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from loguru import logger
from rich.console import Console
from rich.table import Table
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.metrics import calinski_harabasz_score, silhouette_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .config import ClusterRunResult
from .constants import (
    CLUSTER_FEATURE_COLUMNS,
    CLUSTER_MIN_GROUPS,
    CLUSTER_RANDOM_STATE,
    ICEFIRE_COLORS,
    NEUTRAL_BAR,
    QUALITY_SEED,
)
from .enums import ChartMode
from .io_utils import ensure_output_dir, normalize_text, read_table, write_csv_and_optional_parquet, write_json
from .ncmr_cleaning import add_clean_report_columns, preferred_report_column
from .plot_style import add_layout_note, figure_layout, save_plotly_figure

console = Console()
EDA_WARNING = (
    "KMeans clusters are exploratory pattern groups only. "
    "They do not prove root cause, containment need, or process ownership."
)


def parse_group_by(group_by: str) -> list[str]:
    cols = [p.strip() for p in group_by.split(",") if p.strip()]
    if not cols:
        raise ValueError("group_by must contain at least one column")
    return cols


def validate_cluster_bounds(k_min: int, k_max: int) -> None:
    if k_min < 2:
        raise ValueError("k_min must be at least 2")
    if k_max < k_min:
        raise ValueError("k_max must be greater than or equal to k_min")


def prepare_cluster_input(input_path: Path, chart_mode: ChartMode, group_columns: list[str]) -> tuple[pd.DataFrame, list[str]]:
    df = add_clean_report_columns(read_table(input_path))
    selected = []
    for col in group_columns:
        use = preferred_report_column(df, col, chart_mode)
        if use not in df.columns:
            raise ValueError(f"Grouping column not found: {col}")
        selected.append(use)
    for col in ["ncmr_no", "qty", "part_no", "disposition", "freq", "discrepancy_location"]:
        if col not in df.columns:
            raise ValueError(f"Missing required NCMR column: {col}")
    df["qty"] = pd.to_numeric(df["qty"], errors="coerce").fillna(0).clip(lower=0)
    for col in selected:
        df[col] = df[col].map(lambda v: normalize_text(v) or "(blank)")
    return df, selected


def _contains(series: pd.Series, pattern: str) -> pd.Series:
    return series.astype("string").str.contains(pattern, case=False, regex=True, na=False)


def build_group_features(df: pd.DataFrame, group_columns: list[str]) -> pd.DataFrame:
    """Aggregate raw NCMRs into group-level features. No row-level clustering."""
    work = df.copy()
    work["is_scrap"] = work["disposition"].map(lambda v: normalize_text(v) == "Scrap")
    work["is_repeat"] = work["freq"].map(lambda v: normalize_text(v) == "Repeat")
    work["is_rma"] = _contains(work["discrepancy_location"], "RMA|CUSTOMER")
    text = work["discrepancy"].astype("string") if "discrepancy" in work.columns else pd.Series([""] * len(work))
    work["has_tolerance_text"] = text.str.contains(
        r"\b(?:tol|tolerance|outside|over|under|\+/-|±)\b|\d+\.\d+",
        case=False,
        regex=True,
        na=False,
    )
    work["has_inch_mark"] = text.str.contains(r"\d\s*(?:in|inch|\")", case=False, regex=True, na=False)
    work["text_length"] = text.fillna("").str.len()
    grouped = (
        work.groupby(group_columns, dropna=False)
        .agg(
            event_count=("ncmr_no", "count"),
            total_qty=("qty", "sum"),
            avg_qty=("qty", "mean"),
            max_qty=("qty", "max"),
            scrap_rate=("is_scrap", "mean"),
            repeat_rate=("is_repeat", "mean"),
            rma_rate=("is_rma", "mean"),
            tolerance_text_rate=("has_tolerance_text", "mean"),
            inch_mark_rate=("has_inch_mark", "mean"),
            avg_text_length=("text_length", "mean"),
            unique_parts=("part_no", "nunique"),
        )
        .reset_index()
    )
    grouped["group_key"] = grouped[group_columns].astype(str).agg(" | ".join, axis=1)
    return grouped.sort_values(["total_qty", "event_count"], ascending=False).reset_index(drop=True)


def feature_matrix(grouped: pd.DataFrame) -> pd.DataFrame:
    missing = [c for c in CLUSTER_FEATURE_COLUMNS if c not in grouped.columns]
    if missing:
        raise ValueError(f"Missing cluster feature columns: {missing}")
    return grouped[CLUSTER_FEATURE_COLUMNS].astype(float)


def _fit_labels(features: pd.DataFrame, k: int, seed: int) -> tuple[np.ndarray, np.ndarray, float]:
    pipe = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("kmeans", KMeans(n_clusters=k, random_state=seed, n_init="auto")),
        ]
    )
    labels = pipe.fit_predict(features)
    scaled = pipe.named_steps["scaler"].transform(pipe.named_steps["imputer"].transform(features))
    inertia = float(pipe.named_steps["kmeans"].inertia_)
    return labels, scaled, inertia


def evaluate_k_values(features: pd.DataFrame, k_min: int, k_max: int, seed: int = QUALITY_SEED) -> pd.DataFrame:
    if len(features) < CLUSTER_MIN_GROUPS:
        raise ValueError(f"Need at least {CLUSTER_MIN_GROUPS} grouped rows; got {len(features)}")
    rows = []
    for k in range(k_min, min(k_max, len(features) - 1) + 1):
        labels, scaled, inertia = _fit_labels(features, k, seed)
        if len(set(labels)) < 2:
            continue
        rows.append(
            {
                "k": k,
                "silhouette": float(silhouette_score(scaled, labels)),
                "calinski_harabasz": float(calinski_harabasz_score(scaled, labels)),
                "inertia": inertia,
            }
        )
    if not rows:
        raise ValueError("No valid k values produced at least two clusters")
    return pd.DataFrame(rows).sort_values(["silhouette", "calinski_harabasz"], ascending=False)


def profile_clusters(clustered: pd.DataFrame) -> pd.DataFrame:
    profile = (
        clustered.groupby("cluster")
        .agg(
            groups=("group_key", "count"),
            events=("event_count", "sum"),
            total_qty=("total_qty", "sum"),
            avg_qty=("avg_qty", "mean"),
            scrap_rate=("scrap_rate", "mean"),
            repeat_rate=("repeat_rate", "mean"),
            rma_rate=("rma_rate", "mean"),
            tolerance_text_rate=("tolerance_text_rate", "mean"),
            inch_mark_rate=("inch_mark_rate", "mean"),
            unique_parts=("unique_parts", "sum"),
        )
        .reset_index()
        .sort_values("total_qty", ascending=False)
    )
    labels = []
    for _, row in profile.iterrows():
        traits = []
        if row.scrap_rate >= 0.55:
            traits.append("scrap-heavy")
        if row.total_qty >= profile.total_qty.median():
            traits.append("high-qty")
        if row.repeat_rate >= 0.45:
            traits.append("repeat-heavy")
        if row.rma_rate >= 0.25:
            traits.append("customer/RMA-heavy")
        if row.tolerance_text_rate >= 0.60:
            traits.append("tolerance-text")
        if row.inch_mark_rate >= 0.50:
            traits.append("inch-mark")
        labels.append(", ".join(traits[:3]) if traits else "mixed pattern")
    profile["eda_label"] = labels
    profile["warning"] = EDA_WARNING
    return profile


def rounded_profile(profile: pd.DataFrame) -> pd.DataFrame:
    """Return presentation-friendly cluster profile without losing raw CSV detail."""
    cols = [
        "cluster",
        "eda_label",
        "groups",
        "events",
        "total_qty",
        "scrap_rate",
        "repeat_rate",
        "rma_rate",
        "tolerance_text_rate",
        "inch_mark_rate",
        "unique_parts",
    ]
    report = profile[cols].copy()
    for col in ["scrap_rate", "repeat_rate", "rma_rate", "tolerance_text_rate", "inch_mark_rate"]:
        report[col] = report[col].map(lambda v: f"{v:.1%}")
    report["total_qty"] = report["total_qty"].map(lambda v: f"{v:,.0f}")
    return report


def render_cluster_table(profile: pd.DataFrame) -> None:
    report = rounded_profile(profile)
    table = Table(title="NCMR Pattern Discovery — EDA Only", show_lines=True)
    for c in ["cluster", "eda_label", "groups", "events", "total_qty", "scrap_rate", "repeat_rate", "rma_rate"]:
        table.add_column(c, justify="right" if c != "eda_label" else "left")
    for _, r in report.iterrows():
        table.add_row(*[str(r[c]) for c in ["cluster", "eda_label", "groups", "events", "total_qty", "scrap_rate", "repeat_rate", "rma_rate"]])
    console.print(table)
    console.print(f"[yellow]{EDA_WARNING}[/yellow]")


def add_pca_projection(clustered: pd.DataFrame, scaled: np.ndarray) -> pd.DataFrame:
    pts = PCA(n_components=2, random_state=CLUSTER_RANDOM_STATE).fit_transform(scaled)
    out = clustered.copy()
    out["pca_1"], out["pca_2"] = pts[:, 0], pts[:, 1]
    return out


def plot_cluster_scatter(clustered: pd.DataFrame, output_stem: Path) -> None:
    fig = go.Figure()
    for cid, g in clustered.groupby("cluster"):
        fig.add_trace(
            go.Scatter(
                x=g.pca_1,
                y=g.pca_2,
                mode="markers",
                name=f"Cluster {cid}",
                marker={
                    "size": np.clip(np.sqrt(g.total_qty.astype(float)) * 2.2, 8, 42),
                    "color": ICEFIRE_COLORS[int(cid) % len(ICEFIRE_COLORS)],
                    "line": {"color": "white", "width": 1},
                    "opacity": 0.74,
                },
                customdata=np.stack([g.group_key, g.event_count, g.total_qty], axis=-1),
                hovertemplate="%{customdata[0]}<br>Events=%{customdata[1]:,}<br>Qty=%{customdata[2]:,}<extra></extra>",
            )
        )
    fig.update_layout(
        **figure_layout(
            "NCMR Pattern Discovery Scatter",
            "PCA projection of grouped features. Exploratory review only; similarity is not causality.",
            "PCA 1",
            "PCA 2",
        )
    )
    add_layout_note(fig, "EDA only — use to prioritize review, not to assign root cause.")
    save_plotly_figure(fig, output_stem)


def plot_cluster_heatmap(profile: pd.DataFrame, output_stem: Path) -> None:
    cols = ["events", "total_qty", "scrap_rate", "repeat_rate", "rma_rate", "tolerance_text_rate", "inch_mark_rate", "unique_parts"]
    matrix = profile[cols].astype(float)
    scaled = (matrix - matrix.min()) / (matrix.max() - matrix.min()).replace(0, 1)
    fig = go.Figure(
        go.Heatmap(
            z=scaled.to_numpy(),
            x=[c.replace("_", " ").title() for c in cols],
            y=[f"Cluster {int(c)}" for c in profile.cluster],
            colorscale="Blues",
            colorbar={"title": "Relative<br>Intensity"},
            customdata=matrix.to_numpy(),
            hovertemplate="%{y}<br>%{x}: %{customdata:.3f}<extra></extra>",
        )
    )
    fig.update_layout(
        **figure_layout(
            "Cluster Profile Heatmap",
            "EDA only. Relative intensity by cluster; prefer this over scatter for interpretation.",
            "Feature",
            "Cluster",
        )
    )
    fig.update_xaxes(tickangle=-25)
    add_layout_note(fig, "Grouped NCMR patterns only — verify with process evidence.")
    save_plotly_figure(fig, output_stem)


def plot_k_selection(k_scores: pd.DataFrame, selected_k: int, output_stem: Path) -> None:
    fig = go.Figure(
        go.Scatter(
            x=k_scores.k,
            y=k_scores.silhouette,
            mode="lines+markers",
            name="Silhouette",
            line={"color": NEUTRAL_BAR, "width": 4},
            marker={"size": 10},
        )
    )
    fig.add_vline(x=selected_k, line_dash="dot", annotation_text="selected k")
    fig.update_layout(
        **figure_layout(
            "KMeans k-selection Heuristic",
            "EDA only. Selected by highest silhouette within bounded range; inspect profiles.",
            "k",
            "Silhouette Score",
        )
    )
    save_plotly_figure(fig, output_stem)


def dataframe_to_markdown_table(df: pd.DataFrame) -> str:
    """Small no-tabulate markdown table writer for reports."""
    if df.empty:
        return "_No rows._"
    safe = df.astype(str)
    headers = list(safe.columns)
    lines = ["| " + " | ".join(headers) + " |", "|" + "|".join(["---"] * len(headers)) + "|"]
    for _, row in safe.iterrows():
        lines.append("| " + " | ".join(row[h].replace("\n", " ") for h in headers) + " |")
    return "\n".join(lines)


def write_report(path: Path, result: ClusterRunResult, profile: pd.DataFrame, k_scores: pd.DataFrame) -> None:
    ensure_output_dir(path.parent)
    report_profile = rounded_profile(profile)
    best_silhouette = float(k_scores["silhouette"].max()) if not k_scores.empty else float("nan")
    path.write_text(
        "\n".join(
            [
                "# NCMR Pattern Discovery Report",
                "",
                f"**Selected k:** {result.selected_k}",
                f"**Grouped rows clustered:** {result.group_count}",
                f"**Feature count:** {result.feature_count}",
                f"**Best silhouette:** {best_silhouette:.3f}",
                "",
                f"> {result.warning}",
                "",
                "## Cluster profiles",
                "",
                dataframe_to_markdown_table(report_profile),
                "",
                "## Guardrails",
                "",
                "- Grouped features only, not raw row clustering.",
                "- Similarity is not causality.",
                "- Use clusters to prioritize review; verify with process evidence.",
                "- Prefer the heatmap for interpretation; scatter is a spatial sketch.",
            ]
        ),
        encoding="utf-8",
    )


def cluster_ncmr(
    input_path: Path,
    output_dir: Path,
    group_by: str = "department,discrepancy_categories",
    chart_mode: ChartMode = ChartMode.CLEAN,
    k_min: int = 2,
    k_max: int = 4,
    seed: int = QUALITY_SEED,
    export_parquet: bool = True,
) -> ClusterRunResult:
    validate_cluster_bounds(k_min, k_max)
    ensure_output_dir(output_dir)
    clustered, profile, scores, result = _run_cluster_pipeline(
        input_path, group_by, chart_mode, k_min, k_max, seed
    )
    _write_cluster_outputs(clustered, profile, scores, result, output_dir, export_parquet, chart_mode)
    _plot_cluster_outputs(clustered, profile, scores, result.selected_k, output_dir)
    logger.success("NCMR cluster EDA outputs written to {}", output_dir)
    return result


def _run_cluster_pipeline(
    input_path: Path,
    group_by: str,
    chart_mode: ChartMode,
    k_min: int,
    k_max: int,
    seed: int,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, ClusterRunResult]:
    group_columns = parse_group_by(group_by)
    df, selected_columns = prepare_cluster_input(input_path, chart_mode, group_columns)
    grouped = build_group_features(df, selected_columns)
    features = feature_matrix(grouped)
    scores = evaluate_k_values(features, k_min, k_max, seed)
    selected_k = int(scores.iloc[0].k)
    labels, scaled, _ = _fit_labels(features, selected_k, seed)
    clustered = _clustered_groups(grouped, labels, scaled)
    profile = profile_clusters(clustered)
    result = ClusterRunResult(selected_k, len(grouped), len(CLUSTER_FEATURE_COLUMNS), EDA_WARNING)
    return clustered, profile, scores, result


def _clustered_groups(
    grouped: pd.DataFrame, labels: np.ndarray, scaled: np.ndarray
) -> pd.DataFrame:
    clustered = grouped.copy()
    clustered["cluster"] = labels.astype(int)
    return add_pca_projection(clustered, scaled)


def _write_cluster_outputs(
    clustered: pd.DataFrame,
    profile: pd.DataFrame,
    scores: pd.DataFrame,
    result: ClusterRunResult,
    output_dir: Path,
    export_parquet: bool,
    chart_mode: ChartMode,
) -> None:
    write_csv_and_optional_parquet(clustered, output_dir / "clustered_groups.csv", export_parquet)
    write_csv_and_optional_parquet(profile, output_dir / "cluster_summary.csv", export_parquet)
    write_csv_and_optional_parquet(
        rounded_profile(profile), output_dir / "cluster_summary_clean.csv", export_parquet
    )
    write_csv_and_optional_parquet(scores.sort_values("k"), output_dir / "k_selection.csv", export_parquet)
    write_json(output_dir / "cluster_run.json", _cluster_run_payload(result, chart_mode))
    write_report(output_dir / "cluster_profile_report.md", result, profile, scores)
    render_cluster_table(profile)


def _cluster_run_payload(result: ClusterRunResult, chart_mode: ChartMode) -> dict[str, object]:
    return {
        "selected_k": result.selected_k,
        "group_count": result.group_count,
        "feature_count": result.feature_count,
        "chart_mode": chart_mode.value,
        "warning": result.warning,
    }


def _plot_cluster_outputs(
    clustered: pd.DataFrame,
    profile: pd.DataFrame,
    scores: pd.DataFrame,
    selected_k: int,
    output_dir: Path,
) -> None:
    plot_cluster_heatmap(profile, output_dir / "cluster_heatmap")
    plot_cluster_scatter(clustered, output_dir / "cluster_scatter")
    plot_k_selection(scores.sort_values("k"), selected_k, output_dir / "k_selection")
