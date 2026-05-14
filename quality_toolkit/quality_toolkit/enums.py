"""String enums for mode values. Prevent magic-string drift."""
from __future__ import annotations

from enum import StrEnum


class ChartMode(StrEnum):
    CLEAN = "clean"
    RAW = "raw"


class ChaosLevel(StrEnum):
    CLEAN = "clean"
    REALISTIC = "realistic"
    UGLY = "ugly"


class ExportMode(StrEnum):
    RAW = "raw"
    CLEAN = "clean"
    BOTH = "both"


class NcmrScenario(StrEnum):
    MIXED = "mixed"
    BRAKE_FOCUS = "brake_focus"
    PAINT_FOCUS = "paint_focus"
    SUPPLIER_FOCUS = "supplier_focus"


class MeasurementScenario(StrEnum):
    CENTERED = "centered"
    SHIFTED_HIGH = "shifted_high"
    SHIFTED_LOW = "shifted_low"
    NOISY = "noisy"
    BAD = "bad"
