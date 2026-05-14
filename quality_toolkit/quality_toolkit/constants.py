"""Shared constants."""
QUALITY_SEED = 42
DATE_FMT = "%Y-%m-%d"
DATETIME_FMT = "%Y-%m-%dT%H:%M:%S"
PLOT_WIDTH = 1600
PLOT_HEIGHT = 900
PLOT_TEMPLATE = "plotly_white"
PLOT_ATTRIBUTION = "Synthetic demo data | Manufacturing Quality Engineering Portfolio"
PLOT_FONT_FAMILY = "Arial, Helvetica, sans-serif"
PLOT_GRID_COLOR = "rgba(15,23,42,0.08)"
PLOT_AXIS_LINE_COLOR = "rgba(15,23,42,0.35)"
ICEFIRE_COLORS = ["#7391a8", "#477ca8", "#2e5f91", "#1d3f73", "#1b1f42", "#291528", "#481b2f", "#702337", "#9a3a3d", "#c45a44", "#e58552", "#f3b56c"]
NEUTRAL_BAR = "#64748B"
NEUTRAL_BAR_LIGHT = "#94A3B8"
HIGHLIGHT_BAR = "#0F172A"
CUMULATIVE_LINE = ICEFIRE_COLORS[10]
REFERENCE_LINE = "rgba(80,80,80,0.70)"
CONTROL_MEAN_LINE = "#111827"
CONTROL_LIMIT_LINE = "#B45309"
SPEC_LOW_LINE = "#2563EB"
SPEC_HIGH_LINE = "#B91C1C"
PARETO_TOP_N = 8
PARETO_OTHER_LABEL = "Other"
PARETO_HORIZONTAL_LABEL_THRESHOLD = 24
SHORT_AXIS_LABEL_CHARS = 24
LONG_AXIS_LABEL_CHARS = 42
CLUSTER_RANDOM_STATE = QUALITY_SEED
CLUSTER_MIN_GROUPS = 4
CLUSTER_FEATURE_COLUMNS = [
    "event_count", "total_qty", "avg_qty", "max_qty", "scrap_rate",
    "repeat_rate", "rma_rate", "tolerance_text_rate", "inch_mark_rate",
    "avg_text_length", "unique_parts",
]
