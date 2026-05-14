"""Typed configuration and result models."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from pydantic import BaseModel, Field, field_validator

from .constants import QUALITY_SEED
from .enums import ChartMode, ChaosLevel, ExportMode, MeasurementScenario, NcmrScenario


class SpecLimits(BaseModel):
    lsl: float
    usl: float

    @field_validator("usl")
    @classmethod
    def validate_usl(cls, value: float, info) -> float:
        lsl = info.data.get("lsl")
        if lsl is not None and value <= lsl:
            raise ValueError("USL must be greater than LSL.")
        return value


class CapabilityConfig(BaseModel):
    input_path: Path
    output_dir: Path = Path("outputs/cpk")
    column: str = "measurement"
    lsl: float
    usl: float
    group_by: str | None = None
    min_n: int = 50
    min_group_n: int = 5
    export_parquet: bool = True

    @field_validator("input_path")
    @classmethod
    def input_must_exist(cls, value: Path) -> Path:
        if not value.exists():
            raise ValueError(f"Input file not found: {value}")
        return value

    @field_validator("min_n", "min_group_n")
    @classmethod
    def sample_size_positive(cls, value: int) -> int:
        if value < 2:
            raise ValueError("sample-size gates must be at least 2")
        return value


class FakeMeasurementConfig(BaseModel):
    output_path: Path = Path("fake_measurements.csv")
    rows: int = 1000
    scenario: MeasurementScenario = MeasurementScenario.CENTERED
    seed: int = QUALITY_SEED
    lsl: float = 9.90
    usl: float = 10.10
    export_parquet: bool = True

    @field_validator("rows")
    @classmethod
    def rows_positive(cls, value: int) -> int:
        if value < 10:
            raise ValueError("rows must be at least 10")
        return value


class ChaosConfig(BaseModel):
    level: ChaosLevel = ChaosLevel.CLEAN
    export_mode: ExportMode = ExportMode.RAW

    @property
    def enabled(self) -> bool:
        return self.level != ChaosLevel.CLEAN


class FakeNcmrConfig(BaseModel):
    output_path: Path = Path("fake_ncmr_log.csv")
    rows: int = 500
    seed: int = QUALITY_SEED
    scenario: NcmrScenario = NcmrScenario.MIXED
    export_parquet: bool = True
    chaos: ChaosConfig = Field(default_factory=ChaosConfig)

    @field_validator("rows")
    @classmethod
    def rows_positive(cls, value: int) -> int:
        if value < 10:
            raise ValueError("rows must be at least 10")
        return value


@dataclass(frozen=True)
class CapabilityResult:
    count: int
    mean: float
    median: float
    std_dev: float
    minimum: float
    maximum: float
    lsl: float
    usl: float
    spec_width: float
    process_width_6sigma: float
    cp: float
    cpu: float
    cpl: float
    cpk: float
    pass_count: int
    fail_count: int
    fail_rate: float
    ppm_defective: float
    status: str
    recommendation: str
    diagnosis: str
    warnings: str


@dataclass(frozen=True)
class ClusterRunResult:
    selected_k: int
    group_count: int
    feature_count: int
    warning: str
