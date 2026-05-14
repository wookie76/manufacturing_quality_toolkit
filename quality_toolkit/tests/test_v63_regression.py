from pathlib import Path

import pandas as pd

from quality_toolkit.cli import (
    _run_cluster_smoke,
    _run_cpk_smoke,
    _run_measurement_smoke,
    _run_ncmr_analysis_smoke,
    _run_ncmr_generation_smoke,
)
from quality_toolkit.fake_data import _apply_chaos, _row
from quality_toolkit.config import ChaosConfig
from quality_toolkit.enums import ChaosLevel, NcmrScenario


def test_fake_row_keeps_public_schema_and_core_values():
    import random
    from datetime import datetime

    row = _row(random.Random(42), 0, NcmrScenario.BRAKE_FOCUS, datetime(2026, 1, 1), {"combo": 0, "text_num": 0, "inch": 0, "long": 0})

    assert row["ncmr_no"].startswith("NCMR-2026-")
    assert row["qty"] >= 1
    assert "discrepancy_categories" in row
    assert "discrepancy" in row


def test_chaos_refactor_preserves_messy_behavior():
    raw = pd.DataFrame(
        [{"ncmr_no": f"N{i}", "freq": "Repeat", "qty": 5, "department": "Brake", "disposition": "Scrap", "discrepancy_location": "In-Process", "discrepancy_categories": "Operator Error", **{c: "" for c in ["issue_date", "part_no", "customer_rev", "initiator", "assigned_to", "po_no", "wo_no", "vendor_name", "customer_name", "operator", "inspector", "discrepancy", "is_bent_backwards", "is_cosmetic", "is_dimensional", "is_missing_feature"]}} for i in range(30)]
    )
    dirty = _apply_chaos(raw, __import__("random").Random(7), ChaosConfig(level=ChaosLevel.REALISTIC))

    assert len(dirty) >= len(raw)
    assert dirty["freq"].replace("", pd.NA).isna().mean() > 0.4


def test_smoke_helpers_produce_expected_output_groups(tmp_path: Path):
    meas = tmp_path / "fake_measurements_shifted_high.csv"
    ncmr = tmp_path / "fake_ncmr_brake_focus.csv"

    _run_measurement_smoke(meas, export_parquet=False)
    _run_cpk_smoke(meas, tmp_path, export_parquet=False)
    _run_ncmr_generation_smoke(ncmr, export_parquet=False)
    _run_ncmr_analysis_smoke(ncmr, tmp_path, export_parquet=False)
    _run_cluster_smoke(ncmr, tmp_path, export_parquet=False)

    assert (tmp_path / "cpk" / "cpk_summary.csv").exists()
    assert (tmp_path / "ncmr" / "ncmr_summary.json").exists()
    assert (tmp_path / "clusters" / "cluster_summary.csv").exists()
