"""NCMR text normalization for report-quality charts."""
from __future__ import annotations

import re
from typing import Any

import pandas as pd

from .io_utils import normalize_text

REPORT_COLUMNS = ["department", "disposition", "discrepancy_location", "discrepancy_categories"]


def _key(value: object) -> str:
    text = normalize_text(value).replace("&", " AND ")
    return re.sub(r"\s+", " ", re.sub(r"[-_/]+", " ", text.upper())).strip()


DEPARTMENT_ALIASES = {
    "BRAKE": "Brake", "BRAKE DEPT": "Brake", "BRAKE DEPARTMENT": "Brake",
    "PAINT": "Paint", "PAINT DEPT": "Paint", "ENG": "Engineering",
    "ENGINEERING": "Engineering", "OUTSIDE PROC": "Outside Processing",
    "OSP": "Outside Processing", "OUTSIDE PROCESSING": "Outside Processing",
    "MANUAL MACH": "Manual Machining", "MANUAL MACHINING": "Manual Machining",
}
DISPOSITION_ALIASES = {
    "SCRAP": "Scrap", "REWORK": "Rework", "RE WORK": "Rework",
    "RETURN VENDOR": "Return to Vendor", "RETURN TO VENDOR": "Return to Vendor",
    "RTV": "Return to Vendor", "UAI": "Use As Is", "USE AS IS": "Use As Is",
}
LOCATION_ALIASES = {
    "IN PROCESS": "In-Process", "IN PROCESS CAUGHT BY OPERATOR": "In-Process Caught by Operator",
    "IN PROCESS OPERATOR": "In-Process Caught by Operator", "OPERATOR CAUGHT": "In-Process Caught by Operator",
    "INSPECTION SM": "Inspection - Sheet Metal", "INSP SM": "Inspection - Sheet Metal",
    "INSPECTION SHEET METAL": "Inspection - Sheet Metal", "INSPECTION OSP": "Inspection - Outside Processing",
    "INSP OSP": "Inspection - Outside Processing", "INSPECTION OUTSIDE PROCESSING": "Inspection - Outside Processing",
    "CUSTOMER RMA": "External - Customer RMA", "EXTERNAL RMA": "External - Customer RMA",
    "EXTERNAL CUSTOMER RMA": "External - Customer RMA", "FINAL INSPECTION": "Final Inspection", "RECEIVING": "Receiving",
}
CATEGORY_ALIASES = {
    "DIMENSIONAL": "Dimensional Failure", "DIMENSIONAL FAIL": "Dimensional Failure",
    "DIMENSIONAL FAILURE": "Dimensional Failure", "COSMETIC": "Cosmetic Damage",
    "COSMETIC DAMAGE": "Cosmetic Damage", "PAINT": "Painting", "PAINTING": "Painting",
    "PAINTING FINISH": "Painting", "BENT BACKWARDS": "Bent Backwards", "REVERSE BEND": "Bent Backwards",
    "WRONG MATERIAL": "Wrong Material", "MATERIAL MISMATCH": "Wrong Material",
    "MISSING FEATURE": "Missing Feature", "MISS FEATURE": "Missing Feature",
    "OP ERROR": "Operator Error", "OPERATOR ERROR": "Operator Error", "HARDWARE": "Hardware Installed Incorrectly",
    "HW WRONG": "Hardware Installed Incorrectly", "HARDWARE INCORRECT": "Hardware Installed Incorrectly",
    "HARDWARE INSTALLED INCORRECTLY": "Hardware Installed Incorrectly", "WELD": "Weld Defect",
    "WELD DEFECT": "Weld Defect", "WELD ISSUE": "Weld Defect", "CONTAM": "Contamination",
    "CONTAMINATION": "Contamination", "MISSING COMPONENTS": "Missing Components",
    "DOCUMENTATION REVISION ISSUE": "Documentation / Revision Issue", "DOCUMENTATION REVISION": "Documentation / Revision Issue",
}
ALIAS_MAPS = {
    "department": DEPARTMENT_ALIASES,
    "disposition": DISPOSITION_ALIASES,
    "discrepancy_location": LOCATION_ALIASES,
    "discrepancy_categories": CATEGORY_ALIASES,
}


def canonicalize(value: Any, aliases: dict[str, str]) -> str:
    text = normalize_text(value)
    if not text:
        return "(blank)"
    return aliases.get(_key(text), text.strip())


def canonicalize_category_cell(value: Any) -> str:
    text = normalize_text(value)
    if not text:
        return "(blank)"
    out: list[str] = []
    seen: set[str] = set()
    for part in [p.strip() for p in text.split(";") if p.strip()]:
        label = canonicalize(part, CATEGORY_ALIASES)
        if label not in seen:
            out.append(label)
            seen.add(label)
    return ";".join(out) if out else "(blank)"


def clean_qty(series: pd.Series) -> pd.Series:
    qty_text = series.astype("string").str.extract(r"(\d+(?:\.\d+)?)", expand=False)
    return pd.to_numeric(qty_text, errors="coerce").fillna(0).clip(lower=0)


def add_clean_report_columns(df: pd.DataFrame) -> pd.DataFrame:
    cleaned = df.copy().replace(r"^\s*$", pd.NA, regex=True).dropna(how="all").drop_duplicates().reset_index(drop=True)
    for column in REPORT_COLUMNS:
        if column not in cleaned.columns:
            continue
        cleaned[f"{column}_raw"] = cleaned[column]
        if column == "discrepancy_categories":
            cleaned[f"{column}_clean"] = cleaned[column].map(canonicalize_category_cell)
        else:
            cleaned[f"{column}_clean"] = cleaned[column].map(lambda v: canonicalize(v, ALIAS_MAPS[column]))
        cleaned[column] = cleaned[f"{column}_clean"]
    if "qty" in cleaned.columns:
        cleaned["qty_raw"] = cleaned["qty"]
        cleaned["qty"] = clean_qty(cleaned["qty"])
    if "issue_date" in cleaned.columns:
        cleaned["issue_date_raw"] = cleaned["issue_date"]
        cleaned["issue_date"] = pd.to_datetime(cleaned["issue_date"], errors="coerce").dt.strftime("%Y-%m-%d")
    return cleaned


def preferred_report_column(df: pd.DataFrame, base_name: str, chart_mode: object) -> str:
    mode = str(chart_mode)
    if mode.endswith("raw") or mode == "raw":
        raw = f"{base_name}_raw"
        return raw if raw in df.columns else base_name
    clean = f"{base_name}_clean"
    return clean if clean in df.columns else base_name
