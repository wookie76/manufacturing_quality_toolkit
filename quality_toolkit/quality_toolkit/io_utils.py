"""I/O helpers."""
from __future__ import annotations

import importlib.util
import json
import random
from pathlib import Path

import pandas as pd
from loguru import logger


def ensure_output_dir(path: Path) -> None:
    """Create an output directory with a clearer message for unwritable roots."""
    try:
        path.mkdir(parents=True, exist_ok=True)
    except PermissionError as exc:
        raise PermissionError(
            f"Cannot create output directory {path!s}. Choose a writable location, "
            "for example --output-dir outputs/smoke. On a local machine, /mnt/data "
            "may not exist or may require elevated permissions."
        ) from exc


def has_package(package: str) -> bool:
    return importlib.util.find_spec(package) is not None


def require_pyarrow() -> None:
    if not has_package("pyarrow"):
        raise RuntimeError("Parquet support requires pyarrow. Install with: pip install pyarrow")


def read_table(path: Path) -> pd.DataFrame:
    suffix = path.suffix.lower()
    if suffix == ".csv":
        return pd.read_csv(path)
    if suffix == ".parquet":
        require_pyarrow()
        return pd.read_parquet(path, engine="pyarrow")
    if suffix in {".xlsx", ".xls"}:
        return pd.read_excel(path)
    raise ValueError(f"Unsupported input type: {suffix}. Use CSV, Parquet, or Excel.")


def _parquet_safe_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Return DataFrame safe for pyarrow when dirty raw columns mix ints and text.

    Realistic chaos intentionally creates values such as qty='11 pcs'. CSV can hold
    those mixed types, but pyarrow requires a single column type. For Parquet only,
    convert object/string/category columns to nullable strings so export does not
    crash. Clean CSV/Parquet outputs still preserve numeric qty after normalization.
    """
    safe = df.copy()
    for column in safe.columns:
        dtype = safe[column].dtype
        if dtype == "object" or str(dtype).startswith("string") or str(dtype) == "category":
            safe[column] = safe[column].astype("string")
    return safe


def write_table(df: pd.DataFrame, path: Path) -> None:
    ensure_output_dir(path.parent)
    suffix = path.suffix.lower()
    if suffix == ".csv":
        df.to_csv(path, index=False)
        return
    if suffix == ".parquet":
        require_pyarrow()
        try:
            df.to_parquet(path, index=False, engine="pyarrow")
        except Exception as exc:
            # Raw chaos data can mix ints and text in one column. Retry with
            # string-normalized object columns so optional Parquet never kills CLI.
            logger.warning("Retrying Parquet export with string-safe columns for {}: {!r}", path.name, exc)
            _parquet_safe_frame(df).to_parquet(path, index=False, engine="pyarrow")
        return
    if suffix == ".json":
        df.to_json(path, orient="records", indent=2)
        return
    raise ValueError(f"Unsupported output type: {suffix}")


def write_csv_and_optional_parquet(df: pd.DataFrame, csv_path: Path, export_parquet: bool = True) -> None:
    write_table(df, csv_path)
    if not export_parquet:
        return
    try:
        write_table(df, csv_path.with_suffix(".parquet"))
        logger.info("Parquet written with pyarrow engine: {}", csv_path.with_suffix(".parquet"))
    except Exception as exc:
        logger.warning("Skipped Parquet export for {}: {!r}", csv_path.with_suffix(".parquet").name, exc)


def write_json(path: Path, payload: dict) -> None:
    ensure_output_dir(path.parent)
    path.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")


def normalize_text(value: object) -> str:
    if value is None:
        return ""
    try:
        if pd.isna(value):
            return ""
    except (TypeError, ValueError):
        pass
    return str(value).strip()


def weighted_choice(rng: random.Random, items: list[tuple[str, float]]) -> str:
    labels = [item[0] for item in items]
    weights = [item[1] for item in items]
    return rng.choices(labels, weights=weights, k=1)[0]


def safe_rate(numerator: float, denominator: float) -> float:
    return 0.0 if denominator == 0 else numerator / denominator
