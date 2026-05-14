"""Synthetic measurement and NCMR data generation."""
from __future__ import annotations

import random
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from loguru import logger
from tqdm import tqdm

from .config import ChaosConfig, FakeMeasurementConfig, FakeNcmrConfig
from .constants import DATE_FMT, DATETIME_FMT
from .enums import ChaosLevel, ExportMode, MeasurementScenario, NcmrScenario
from .io_utils import ensure_output_dir, weighted_choice, write_table
from .ncmr_cleaning import add_clean_report_columns

NCMR_COLUMNS = [
    "ncmr_no",
    "issue_date",
    "freq",
    "part_no",
    "customer_rev",
    "qty",
    "initiator",
    "department",
    "disposition",
    "assigned_to",
    "discrepancy_location",
    "po_no",
    "wo_no",
    "vendor_name",
    "customer_name",
    "discrepancy_categories",
    "operator",
    "inspector",
    "discrepancy",
    "is_bent_backwards",
    "is_cosmetic",
    "is_dimensional",
    "is_missing_feature",
]

DEPARTMENT_WEIGHTS = [
    ("Brake", 0.24),
    ("Engineering", 0.18),
    ("Paint", 0.13),
    ("Outside Processing", 0.07),
    ("Handling", 0.07),
    ("Hardware", 0.05),
    ("Laser", 0.05),
    ("Weld", 0.05),
    ("Deburr", 0.03),
    ("Manual Machining", 0.03),
    ("Assembly", 0.10),
]

DISPOSITION_WEIGHTS = [
    ("Scrap", 0.67),
    ("Rework", 0.26),
    ("Return to Vendor", 0.05),
    ("Use As Is", 0.01),
    ("Other", 0.01),
]

LOCATION_WEIGHTS = [
    ("In-Process", 0.67),
    ("In-Process Caught by Operator", 0.14),
    ("Inspection - Sheet Metal", 0.07),
    ("Inspection - Outside Processing", 0.05),
    ("Receiving", 0.02),
    ("Final Inspection", 0.02),
    ("External - Customer RMA", 0.03),
]

CATEGORY_WEIGHTS = [
    ("Dimensional Failure", 0.36),
    ("Cosmetic Damage", 0.16),
    ("Painting", 0.09),
    ("Bent Backwards", 0.08),
    ("Wrong Material", 0.06),
    ("Missing Feature", 0.05),
    ("Operator Error", 0.05),
    ("Hardware Installed Incorrectly", 0.04),
    ("Weld Defect", 0.04),
    ("Contamination", 0.03),
    ("Missing Components", 0.02),
    ("Documentation / Revision Issue", 0.02),
]

FREQ_WEIGHTS = [("Repeat", 0.60), ("New", 0.22), ("NPI", 0.15), ("Up Rev", 0.03)]

ALIASES = {
    "department": {
        "Brake": ["BRAKE", "Brake Dept"],
        "Engineering": ["ENG"],
        "Outside Processing": ["OSP", "Outside Proc"],
        "Paint": ["PAINT"],
    },
    "disposition": {
        "Scrap": ["SCRAP", "scrap"],
        "Rework": ["REWORK", "re-work"],
        "Return to Vendor": ["RTV"],
    },
    "discrepancy_location": {
        "In-Process": ["In Process"],
        "Inspection - Sheet Metal": ["Inspection - SM"],
        "Inspection - Outside Processing": ["Inspection - OSP"],
        "External - Customer RMA": ["Customer RMA"],
    },
    "discrepancy_categories": {
        "Dimensional Failure": ["DIMENSIONAL FAILURE", "Dimensional"],
        "Operator Error": ["OP ERROR", "OPERATOR ERROR", "Op Error"],
        "Cosmetic Damage": ["COSMETIC DAMAGE"],
        "Painting": ["PAINTING"],
        "Hardware Installed Incorrectly": ["HW wrong"],
    },
}

TEMPLATES = {
    "Dimensional Failure": "Feature measured outside tolerance at inspection.",
    "Cosmetic Damage": "Visible scratches found on controlled surface.",
    "Painting": "Paint coverage inconsistent on visible face.",
    "Bent Backwards": "Formed feature oriented opposite drawing requirement.",
    "Wrong Material": "Material thickness did not match bill of material.",
    "Missing Feature": "Required hole or slot missing from part.",
    "Operator Error": "Operation performed using incorrect setup.",
    "Hardware Installed Incorrectly": "Hardware installed on wrong side of part.",
    "Weld Defect": "Weld finish did not meet requirement.",
    "Contamination": "Foreign material found before next operation.",
    "Missing Components": "Required component missing from assembly.",
    "Documentation / Revision Issue": "Routing and drawing revision did not align.",
}

SCENARIO_OVERRIDES = {
    NcmrScenario.BRAKE_FOCUS: (
        0.55,
        "Brake",
        ["Bent Backwards", "Dimensional Failure", "Operator Error"],
    ),
    NcmrScenario.PAINT_FOCUS: (
        0.55,
        "Paint",
        ["Painting", "Cosmetic Damage", "Contamination"],
    ),
    NcmrScenario.SUPPLIER_FOCUS: (
        0.45,
        "Outside Processing",
        ["Wrong Material", "Documentation / Revision Issue", "Cosmetic Damage"],
    ),
}


def scenario_params(scenario: MeasurementScenario, lsl: float, usl: float) -> tuple[float, float]:
    target = (lsl + usl) / 2.0
    width = usl - lsl
    return {
        MeasurementScenario.CENTERED: (target, width / 8.0),
        MeasurementScenario.SHIFTED_HIGH: (target + width * 0.25, width / 9.0),
        MeasurementScenario.SHIFTED_LOW: (target - width * 0.25, width / 9.0),
        MeasurementScenario.NOISY: (target, width / 4.0),
        MeasurementScenario.BAD: (target + width * 0.25, width / 3.5),
    }[scenario]


def make_fake_measurements(config: FakeMeasurementConfig) -> pd.DataFrame:
    rng = np.random.default_rng(config.seed)
    mean, sigma = scenario_params(config.scenario, config.lsl, config.usl)
    start = datetime(2026, 1, 1)
    records = [
        _measurement_row(
            rng, idx, config.rows, config.scenario, start, mean, sigma, config.lsl, config.usl
        )
        for idx in range(config.rows)
    ]
    df = pd.DataFrame(records)
    _write_main_and_optional_parquet(df, config.output_path, config.export_parquet)
    logger.success("Fake measurement data written to {}", config.output_path)
    return df


def _measurement_row(
    rng: np.random.Generator,
    idx: int,
    total_rows: int,
    scenario: MeasurementScenario,
    start: datetime,
    mean: float,
    sigma: float,
    lsl: float,
    usl: float,
) -> dict[str, object]:
    machine = str(rng.choice(["MACHINE_A", "MACHINE_B", "MACHINE_C", "MACHINE_D"]))
    shift = {
        "MACHINE_A": 0.0,
        "MACHINE_B": sigma * 0.4,
        "MACHINE_C": -sigma * 0.3,
        "MACHINE_D": sigma * 0.15,
    }[machine]
    line = str(rng.choice(["LINE_1", "LINE_2", "LINE_3"]))
    operator = str(
        rng.choice(["OPERATOR_001", "OPERATOR_002", "OPERATOR_003", "OPERATOR_004"])
    )
    drift = _measurement_drift(idx, total_rows, scenario, sigma)
    value = round(float(rng.normal(mean + shift + drift, sigma)), 5)
    return {
        "part_id": f"PART-{idx + 1:06d}",
        "timestamp": (start + timedelta(minutes=idx * 15)).strftime(DATETIME_FMT),
        "line": line,
        "machine": machine,
        "operator": operator,
        "measurement": value,
        "lsl": lsl,
        "usl": usl,
        "scenario": scenario.value,
    }


def _measurement_drift(
    idx: int, total_rows: int, scenario: MeasurementScenario, sigma: float
) -> float:
    if scenario != MeasurementScenario.BAD:
        return 0.0
    return (idx / max(total_rows - 1, 1)) * sigma * 2.0


def _write_main_and_optional_parquet(
    df: pd.DataFrame, output_path: Path, export_parquet: bool
) -> None:
    write_table(df, output_path)
    if not export_parquet or output_path.suffix == ".parquet":
        return
    try:
        write_table(df, output_path.with_suffix(".parquet"))
    except RuntimeError as exc:
        logger.warning("Skipped Parquet export: {}", exc)


def _rates(level: ChaosLevel) -> dict[str, float]:
    if level == ChaosLevel.CLEAN:
        return {
            "blank": 0.0,
            "dup": 0.0,
            "missing_freq": 0.0,
            "missing_qty": 0.0,
            "missing_core": 0.0,
            "alias": 0.0,
            "text_num": 0.0,
            "inch": 0.0,
            "long": 0.0,
            "combo": 0.22,
            "qty_text": 0.0,
        }
    if level == ChaosLevel.REALISTIC:
        return {
            "blank": 0.015,
            "dup": 0.02,
            "missing_freq": 0.70,
            "missing_qty": 0.02,
            "missing_core": 0.02,
            "alias": 0.18,
            "text_num": 0.30,
            "inch": 0.18,
            "long": 0.10,
            "combo": 0.25,
            "qty_text": 0.03,
        }
    return {
        "blank": 0.03,
        "dup": 0.05,
        "missing_freq": 0.82,
        "missing_qty": 0.06,
        "missing_core": 0.06,
        "alias": 0.34,
        "text_num": 0.45,
        "inch": 0.28,
        "long": 0.22,
        "combo": 0.34,
        "qty_text": 0.12,
    }


def _fake_qty(rng: random.Random) -> int:
    return max(1, min(int(rng.lognormvariate(1.65, 1.10)), 180))


def _fake_part(rng: random.Random) -> str:
    suffix = rng.choice(["", "-1", "-2", "-A"])
    return f"FAKE-{rng.randint(1000, 9999)}-{rng.randint(10000, 99999)}{suffix}"


def _maybe_alias(rng: random.Random, column: str, value: Any, rate: float) -> Any:
    if not isinstance(value, str) or rng.random() >= rate:
        return value
    return rng.choice(ALIASES.get(column, {}).get(value, [value]))


def _row(
    rng: random.Random,
    idx: int,
    scenario: NcmrScenario,
    start: datetime,
    rates: dict[str, float],
) -> dict[str, Any]:
    dept, category = _defect_context(rng, scenario)
    categories = _category_cell(rng, category, rates["combo"])
    text = _discrepancy_text(rng, category, rates)
    return {
        **_identity_fields(rng, idx, start),
        **_workflow_fields(rng, dept, categories),
        **_discrepancy_fields(rng, text),
        **_flag_fields(category),
    }


def _defect_context(rng: random.Random, scenario: NcmrScenario) -> tuple[str, str]:
    category = weighted_choice(rng, CATEGORY_WEIGHTS)
    department = weighted_choice(rng, DEPARTMENT_WEIGHTS)
    override = SCENARIO_OVERRIDES.get(scenario)
    if override is None:
        return department, category
    probability, scenario_department, categories = override
    if rng.random() >= probability:
        return department, category
    return scenario_department, rng.choice(categories)


def _category_cell(rng: random.Random, primary: str, combo_rate: float) -> str:
    if rng.random() >= combo_rate:
        return primary
    secondary = weighted_choice(rng, CATEGORY_WEIGHTS)
    if secondary == primary:
        return primary
    return f"{primary};{secondary}"


def _discrepancy_text(
    rng: random.Random, category: str, rates: dict[str, float]
) -> str:
    text = TEMPLATES.get(category, "Nonconformance detected.")
    suffixes: list[str] = []
    if rng.random() < rates["text_num"]:
        suffixes.append(f"Measured {rng.uniform(0.006, 0.125):.3f} over tolerance.")
    if rng.random() < rates["inch"]:
        suffixes.append(f"Gap approx {rng.uniform(0.010, 0.090):.3f}\".")
    if rng.random() < rates["long"]:
        suffixes.append(
            "Additional notes: verify setup, traveler, drawing revision, and "
            "containment before disposition."
        )
    return " ".join([text, *suffixes])


def _identity_fields(rng: random.Random, idx: int, start: datetime) -> dict[str, Any]:
    issue_date = (start + timedelta(days=rng.randint(0, 150))).strftime(DATE_FMT)
    return {
        "ncmr_no": f"NCMR-2026-{idx + 1:05d}",
        "issue_date": issue_date,
        "freq": weighted_choice(rng, FREQ_WEIGHTS),
        "part_no": _fake_part(rng),
        "customer_rev": rng.choice(["A", "B", "C", "REV 01", "REV 02"]),
        "qty": _fake_qty(rng),
        "initiator": f"INITIATOR_{rng.randint(1, 12):03d}",
    }


def _workflow_fields(rng: random.Random, dept: str, categories: str) -> dict[str, Any]:
    return {
        "department": dept,
        "disposition": weighted_choice(rng, DISPOSITION_WEIGHTS),
        "assigned_to": f"OWNER_{rng.randint(1, 10):03d}",
        "discrepancy_location": weighted_choice(rng, LOCATION_WEIGHTS),
        "po_no": f"PO-{rng.randint(100000, 999999)}" if rng.random() < 0.55 else "",
        "wo_no": f"WO-{rng.randint(100000, 999999)}",
        "vendor_name": f"VENDOR_{rng.randint(1, 20):03d}" if rng.random() < 0.08 else "",
        "customer_name": f"CUSTOMER_{rng.randint(1, 8):03d}",
        "discrepancy_categories": categories,
    }


def _discrepancy_fields(rng: random.Random, text: str) -> dict[str, Any]:
    return {
        "operator": f"OPERATOR_{rng.randint(1, 30):03d}" if rng.random() < 0.36 else "",
        "inspector": f"INSPECTOR_{rng.randint(1, 8):03d}" if rng.random() < 0.03 else "",
        "discrepancy": text,
    }


def _flag_fields(category: str) -> dict[str, int]:
    return {
        "is_bent_backwards": int(category == "Bent Backwards"),
        "is_cosmetic": int(category == "Cosmetic Damage"),
        "is_dimensional": int(category == "Dimensional Failure"),
        "is_missing_feature": int(category == "Missing Feature"),
    }


def _apply_chaos(df: pd.DataFrame, rng: random.Random, chaos: ChaosConfig) -> pd.DataFrame:
    rates = _rates(chaos.level)
    if chaos.level == ChaosLevel.CLEAN:
        return df
    dirty = df.copy().astype("object")
    _apply_missingness(dirty, rng, rates)
    _apply_aliases(dirty, rng, rates["alias"])
    _apply_dirty_quantities(dirty, rng, rates["qty_text"])
    return _append_row_chaos(dirty, rng, rates)


def _apply_missingness(
    dirty: pd.DataFrame, rng: random.Random, rates: dict[str, float]
) -> None:
    for idx in dirty.index:
        if rng.random() < rates["missing_freq"]:
            dirty.at[idx, "freq"] = ""
        if rng.random() < rates["missing_qty"]:
            dirty.at[idx, "qty"] = ""
        for column in ["department", "disposition", "discrepancy_location"]:
            if rng.random() < rates["missing_core"]:
                dirty.at[idx, column] = ""


def _apply_aliases(dirty: pd.DataFrame, rng: random.Random, alias_rate: float) -> None:
    columns = ["department", "disposition", "discrepancy_location", "discrepancy_categories"]
    for idx in dirty.index:
        for column in columns:
            dirty.at[idx, column] = _maybe_alias(rng, column, dirty.at[idx, column], alias_rate)


def _apply_dirty_quantities(dirty: pd.DataFrame, rng: random.Random, rate: float) -> None:
    for idx in dirty.index:
        qty = dirty.at[idx, "qty"]
        if qty != "" and rng.random() < rate:
            dirty.at[idx, "qty"] = f"{qty} pcs"


def _append_row_chaos(
    dirty: pd.DataFrame, rng: random.Random, rates: dict[str, float]
) -> pd.DataFrame:
    duplicates = _sample_duplicates(dirty, rng, rates["dup"])
    blanks = _blank_rows(len(dirty), rates["blank"])
    return pd.concat([dirty, duplicates, blanks], ignore_index=True)[NCMR_COLUMNS]


def _sample_duplicates(df: pd.DataFrame, rng: random.Random, rate: float) -> pd.DataFrame:
    count = round(len(df) * rate)
    if count <= 0:
        return df.iloc[0:0].copy()
    return df.sample(n=count, random_state=rng.randint(0, 10_000_000))


def _blank_rows(row_count: int, rate: float) -> pd.DataFrame:
    blank_count = round(row_count * rate)
    rows = [{column: "" for column in NCMR_COLUMNS} for _ in range(blank_count)]
    return pd.DataFrame(rows, columns=NCMR_COLUMNS)


def normalize_generated_ncmr(raw_df: pd.DataFrame) -> pd.DataFrame:
    cleaned = add_clean_report_columns(raw_df)
    extra = [column for column in cleaned.columns if column not in NCMR_COLUMNS]
    return cleaned[NCMR_COLUMNS + extra]


def _write_ncmr_exports(
    raw_df: pd.DataFrame,
    clean_df: pd.DataFrame,
    output_path: Path,
    export_parquet: bool,
    mode: ExportMode,
) -> pd.DataFrame:
    primary = clean_df if mode == ExportMode.CLEAN else raw_df
    write_table(primary, output_path)
    if mode == ExportMode.BOTH:
        write_table(clean_df, output_path.with_name(f"{output_path.stem}_clean{output_path.suffix}"))
    if export_parquet and output_path.suffix != ".parquet":
        _write_optional_ncmr_parquet(primary, clean_df, output_path, mode)
    return primary


def _write_optional_ncmr_parquet(
    primary: pd.DataFrame, clean_df: pd.DataFrame, output_path: Path, mode: ExportMode
) -> None:
    try:
        write_table(primary, output_path.with_suffix(".parquet"))
        if mode == ExportMode.BOTH:
            clean_path = output_path.with_name(f"{output_path.stem}_clean.parquet")
            write_table(clean_df, clean_path)
    except Exception as exc:
        logger.warning("Skipped NCMR Parquet export: {!r}", exc)


def make_fake_ncmr(config: FakeNcmrConfig) -> pd.DataFrame:
    rng = random.Random(config.seed)
    ensure_output_dir(config.output_path.parent)
    raw = _make_base_ncmr_frame(config, rng)
    raw = _apply_chaos(raw, rng, config.chaos)
    clean = normalize_generated_ncmr(raw)
    output = _write_ncmr_exports(
        raw,
        clean,
        config.output_path,
        config.export_parquet,
        config.chaos.export_mode,
    )
    logger.success(
        "Fake NCMR data written to {} with chaos={} export_mode={}",
        config.output_path,
        config.chaos.level.value,
        config.chaos.export_mode.value,
    )
    return output


def _make_base_ncmr_frame(config: FakeNcmrConfig, rng: random.Random) -> pd.DataFrame:
    start = datetime(2026, 1, 1)
    rates = _rates(config.chaos.level)
    rows = [
        _row(rng, idx, config.scenario, start, rates)
        for idx in tqdm(range(config.rows), desc="Generating fake NCMRs")
    ]
    return pd.DataFrame(rows, columns=NCMR_COLUMNS)
