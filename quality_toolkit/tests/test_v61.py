from pathlib import Path

import math
import pandas as pd
import pytest

from quality_toolkit.cluster_eda import build_group_features, cluster_ncmr, parse_group_by, validate_cluster_bounds
from quality_toolkit.config import ChaosConfig, FakeNcmrConfig, SpecLimits
from quality_toolkit.cpk import calculate_capability
from quality_toolkit.enums import ChartMode, ChaosLevel, ExportMode
from quality_toolkit.fake_data import make_fake_ncmr
from quality_toolkit.ncmr import collapse_top_n_with_other
from quality_toolkit.ncmr_cleaning import add_clean_report_columns, canonicalize_category_cell
from quality_toolkit.plot_style import needs_horizontal_pareto, shorten_label


def test_enums_prevent_magic_string_drift():
    assert ChartMode.CLEAN.value == "clean"
    assert ChaosLevel.REALISTIC.value == "realistic"
    assert ExportMode.BOTH.value == "both"


def test_cpk_zero_variance_invalid():
    result = calculate_capability(pd.Series([10.0] * 10), SpecLimits(lsl=9.9, usl=10.1), min_n=2)
    assert math.isnan(result.cp)
    assert result.status == "Invalid"


def test_clean_report_columns_collapse_aliases():
    df = pd.DataFrame({"ncmr_no":["N1","N2"],"issue_date":["2026-01-01","2026-01-02"],"freq":["Repeat","New"],"part_no":["P1","P2"],"qty":["12 pcs",3],"department":["BRAKE","Brake Dept"],"disposition":["SCRAP","scrap"],"discrepancy_location":["Inspection - SM","In Process"],"discrepancy_categories":["OP ERROR;Operator Error","Dimensional fail"]})
    clean = add_clean_report_columns(df)
    assert clean.department.tolist() == ["Brake", "Brake"]
    assert clean.disposition.tolist() == ["Scrap", "Scrap"]
    assert clean.qty.tolist() == [12, 3]
    assert clean.discrepancy_categories.iloc[0] == "Operator Error"
    assert "department_raw" in clean.columns


def test_category_combo_canonicalization_deduplicates():
    assert canonicalize_category_cell("OP ERROR;Operator Error;Dimensional fail") == "Operator Error;Dimensional Failure"


def test_missing_labels_safe():
    labels = pd.Series([float("nan"), "Very Long Label That Forces Horizontal"])
    assert needs_horizontal_pareto(labels)
    assert shorten_label(float("nan")) == "(blank)"


def test_top_n_other_bucket():
    df = pd.DataFrame({"label":[f"C{i}" for i in range(10)],"event_count":[1]*10,"total_qty":list(range(10,0,-1)),"scrap_events":[0]*10})
    df["qty_share"] = df.total_qty / df.total_qty.sum(); df["cum_qty_share"] = df.qty_share.cumsum()
    out = collapse_top_n_with_other(df, "label", top_n=3)
    assert out.label.tolist() == ["C0","C1","C2","Other"]
    assert round(out.qty_share.sum(), 10) == 1


def _sample_ncmr(n=60):
    rows=[]
    depts=["Brake","Paint","Engineering","Assembly"]
    cats=["Dimensional Failure","Painting","Documentation / Revision Issue","Operator Error"]
    for i in range(n):
        rows.append({"ncmr_no":f"N{i}","issue_date":"2026-01-01","freq":"Repeat" if i%3==0 else "New","part_no":f"P{i%12}","qty":(i%9)+1,"department":depts[i%4],"disposition":"Scrap" if i%2==0 else "Rework","discrepancy_location":"External - Customer RMA" if i%10==0 else "In-Process","discrepancy_categories":cats[i%4],"discrepancy":"outside tolerance by 0.010 inch" if i%4==0 else "synthetic issue"})
    return pd.DataFrame(rows)


def test_cluster_guardrails_and_outputs(tmp_path: Path):
    inp = tmp_path / "ncmr.csv"; out = tmp_path / "clusters"; _sample_ncmr().to_csv(inp, index=False)
    result = cluster_ncmr(inp, out, "department,discrepancy_categories", ChartMode.CLEAN, 2, 3, 42, False)
    assert result.selected_k in {2, 3}
    assert "exploratory" in result.warning
    assert (out / "clustered_groups.csv").exists()
    assert (out / "cluster_profile_report.md").exists()


def test_fake_ncmr_realistic_chaos(tmp_path: Path):
    out = tmp_path / "fake.csv"
    df = make_fake_ncmr(FakeNcmrConfig(output_path=out, rows=200, scenario="brake_focus", export_parquet=False, chaos=ChaosConfig(level=ChaosLevel.REALISTIC, export_mode=ExportMode.BOTH)))
    assert out.exists()
    assert (tmp_path / "fake_clean.csv").exists()
    assert len(df) >= 200
    assert df.freq.replace("", pd.NA).isna().mean() > .45


def test_parse_and_validate_cluster_bounds():
    assert parse_group_by("department, discrepancy_categories, ") == ["department", "discrepancy_categories"]
    with pytest.raises(ValueError): validate_cluster_bounds(1, 3)
    with pytest.raises(ValueError): validate_cluster_bounds(4, 3)

from quality_toolkit.io_utils import write_table


def test_dirty_raw_qty_parquet_export_does_not_crash(tmp_path: Path):
    pytest.importorskip("pyarrow")
    df = pd.DataFrame({"qty": [1, "11 pcs", "qty 3"], "label": ["A", "B", "C"]})
    path = tmp_path / "dirty.parquet"
    write_table(df, path)
    assert path.exists()

from quality_toolkit.cluster_eda import dataframe_to_markdown_table, rounded_profile
from quality_toolkit.plot_style import set_html_only


def test_markdown_report_fallback_needs_no_tabulate():
    df = pd.DataFrame({"cluster": [0], "eda_label": ["mixed pattern"], "events": [3]})
    md = dataframe_to_markdown_table(df)
    assert "| cluster | eda_label | events |" in md
    assert "mixed pattern" in md


def test_rounded_cluster_profile_is_human_readable():
    profile = pd.DataFrame({
        "cluster": [0], "eda_label": ["high scrap"], "groups": [2], "events": [10],
        "total_qty": [1234.0], "scrap_rate": [0.6789], "repeat_rate": [0.1234],
        "rma_rate": [0.0], "tolerance_text_rate": [0.5], "inch_mark_rate": [0.25],
        "unique_parts": [9], "warning": ["warn"],
    })
    report = rounded_profile(profile)
    assert report.loc[0, "total_qty"] == "1,234"
    assert report.loc[0, "scrap_rate"] == "67.9%"


def test_html_only_toggle_does_not_crash():
    set_html_only(True)
    set_html_only(False)

from quality_toolkit.ncmr import _top_driver_text, _add_top_driver_callout
import plotly.graph_objects as go


def test_top_driver_callout_is_compact_and_positioned_inside_plot():
    top_df = pd.DataFrame({"full_label": ["Brake"], "total_qty": [3668], "qty_share": [0.731]})
    text = _top_driver_text(top_df)
    assert "Top driver" in text
    assert "Clean report" not in text
    fig = go.Figure()
    _add_top_driver_callout(fig, text)
    annotation = fig.layout.annotations[0]
    assert annotation.x == 0.985
    assert annotation.y == 0.965
    assert annotation.xanchor == "right"
    assert annotation.yanchor == "top"
