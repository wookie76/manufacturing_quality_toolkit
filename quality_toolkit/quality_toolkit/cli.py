"""Typer CLI."""
from __future__ import annotations

from pathlib import Path
from typing import Annotated

import typer
from loguru import logger

from .cluster_eda import cluster_ncmr
from .config import CapabilityConfig, ChaosConfig, FakeMeasurementConfig, FakeNcmrConfig
from .constants import QUALITY_SEED
from .cpk import analyze_capability
from .enums import ChartMode, ChaosLevel, ExportMode, MeasurementScenario, NcmrScenario
from .fake_data import make_fake_measurements, make_fake_ncmr
from .io_utils import ensure_output_dir
from .ncmr import analyze_ncmr
from .plot_style import set_html_only
from .runtime import timed_step

APP = typer.Typer(
    add_completion=False,
    no_args_is_help=True,
    help="Manufacturing Quality Engineering Toolkit",
)


def _enum(enum_cls, value: str):
    try:
        return enum_cls(value)
    except ValueError as exc:
        valid = ", ".join(item.value for item in enum_cls)
        raise typer.BadParameter(f"Expected one of: {valid}") from exc


@APP.command("make-fake-measurements")
def cli_make_fake_measurements(
    output: Annotated[Path, typer.Option("--output", "-o")] = Path("fake_measurements.csv"),
    rows: Annotated[int, typer.Option("--rows")] = 1000,
    scenario: Annotated[str, typer.Option("--scenario")] = "centered",
    seed: Annotated[int, typer.Option("--seed")] = QUALITY_SEED,
    lsl: Annotated[float, typer.Option("--lsl")] = 9.90,
    usl: Annotated[float, typer.Option("--usl")] = 10.10,
    export_parquet: Annotated[bool, typer.Option("--parquet/--no-parquet")] = True,
) -> None:
    make_fake_measurements(
        FakeMeasurementConfig(
            output_path=output,
            rows=rows,
            scenario=_enum(MeasurementScenario, scenario),
            seed=seed,
            lsl=lsl,
            usl=usl,
            export_parquet=export_parquet,
        )
    )


@APP.command("analyze-cpk")
def cli_analyze_cpk(
    input_path: Annotated[Path, typer.Option("--input", "-i")],
    column: Annotated[str, typer.Option("--column", "-c")] = "measurement",
    lsl: Annotated[float, typer.Option("--lsl")] = 9.90,
    usl: Annotated[float, typer.Option("--usl")] = 10.10,
    output_dir: Annotated[Path, typer.Option("--output-dir", "-o")] = Path("outputs/cpk"),
    group_by: Annotated[str | None, typer.Option("--group-by")] = None,
    min_n: Annotated[int, typer.Option("--min-n")] = 50,
    min_group_n: Annotated[int, typer.Option("--min-group-n")] = 5,
    export_parquet: Annotated[bool, typer.Option("--parquet/--no-parquet")] = True,
    html_only: Annotated[bool, typer.Option("--html-only/--png")] = False,
) -> None:
    set_html_only(html_only)
    analyze_capability(
        CapabilityConfig(
            input_path=input_path,
            output_dir=output_dir,
            column=column,
            lsl=lsl,
            usl=usl,
            group_by=group_by,
            min_n=min_n,
            min_group_n=min_group_n,
            export_parquet=export_parquet,
        )
    )


@APP.command("make-fake-ncmr")
def cli_make_fake_ncmr(
    output: Annotated[Path, typer.Option("--output", "-o")] = Path("fake_ncmr_log.csv"),
    rows: Annotated[int, typer.Option("--rows")] = 500,
    scenario: Annotated[str, typer.Option("--scenario")] = "mixed",
    seed: Annotated[int, typer.Option("--seed")] = QUALITY_SEED,
    export_parquet: Annotated[bool, typer.Option("--parquet/--no-parquet")] = True,
    chaos_level: Annotated[str, typer.Option("--chaos-level")] = "clean",
    export_mode: Annotated[str, typer.Option("--export-mode")] = "raw",
) -> None:
    make_fake_ncmr(
        FakeNcmrConfig(
            output_path=output,
            rows=rows,
            scenario=_enum(NcmrScenario, scenario),
            seed=seed,
            export_parquet=export_parquet,
            chaos=ChaosConfig(
                level=_enum(ChaosLevel, chaos_level),
                export_mode=_enum(ExportMode, export_mode),
            ),
        )
    )


@APP.command("analyze-ncmr")
def cli_analyze_ncmr(
    input_path: Annotated[Path, typer.Option("--input", "-i")],
    output_dir: Annotated[Path, typer.Option("--output-dir", "-o")] = Path("outputs/ncmr"),
    export_parquet: Annotated[bool, typer.Option("--parquet/--no-parquet")] = True,
    chart_mode: Annotated[str, typer.Option("--chart-mode")] = "clean",
    html_only: Annotated[bool, typer.Option("--html-only/--png")] = False,
) -> None:
    set_html_only(html_only)
    analyze_ncmr(input_path, output_dir, export_parquet, _enum(ChartMode, chart_mode))


@APP.command("cluster-ncmr")
def cli_cluster_ncmr(
    input_path: Annotated[Path, typer.Option("--input", "-i")],
    output_dir: Annotated[Path, typer.Option("--output-dir", "-o")] = Path("outputs/clusters"),
    group_by: Annotated[str, typer.Option("--group-by")] = "department,discrepancy_categories",
    chart_mode: Annotated[str, typer.Option("--chart-mode")] = "clean",
    k_min: Annotated[int, typer.Option("--k-min")] = 2,
    k_max: Annotated[int, typer.Option("--k-max")] = 4,
    seed: Annotated[int, typer.Option("--seed")] = QUALITY_SEED,
    export_parquet: Annotated[bool, typer.Option("--parquet/--no-parquet")] = True,
    html_only: Annotated[bool, typer.Option("--html-only/--png")] = False,
) -> None:
    set_html_only(html_only)
    cluster_ncmr(
        input_path,
        output_dir,
        group_by,
        _enum(ChartMode, chart_mode),
        k_min,
        k_max,
        seed,
        export_parquet,
    )


@APP.command("smoke-test")
def cli_smoke_test(
    output_dir: Annotated[Path, typer.Option("--output-dir", "-o")] = Path("outputs/smoke"),
    export_parquet: Annotated[bool, typer.Option("--parquet/--no-parquet")] = True,
    html_only: Annotated[bool, typer.Option("--html-only/--png")] = False,
) -> None:
    set_html_only(html_only)
    ensure_output_dir(output_dir)
    meas_path = output_dir / "fake_measurements_shifted_high.csv"
    ncmr_path = output_dir / "fake_ncmr_brake_focus.csv"
    _run_measurement_smoke(meas_path, export_parquet)
    _run_cpk_smoke(meas_path, output_dir, export_parquet)
    _run_ncmr_generation_smoke(ncmr_path, export_parquet)
    _run_ncmr_analysis_smoke(ncmr_path, output_dir, export_parquet)
    _run_cluster_smoke(ncmr_path, output_dir, export_parquet)
    logger.success("Smoke test complete: {}", output_dir)


def _run_measurement_smoke(meas_path: Path, export_parquet: bool) -> None:
    with timed_step("fake measurement generation"):
        make_fake_measurements(
            FakeMeasurementConfig(
                output_path=meas_path,
                rows=600,
                scenario=MeasurementScenario.SHIFTED_HIGH,
                export_parquet=export_parquet,
            )
        )


def _run_cpk_smoke(meas_path: Path, output_dir: Path, export_parquet: bool) -> None:
    with timed_step("Cpk analysis"):
        analyze_capability(
            CapabilityConfig(
                input_path=meas_path,
                output_dir=output_dir / "cpk",
                column="measurement",
                lsl=9.90,
                usl=10.10,
                group_by="machine",
                export_parquet=export_parquet,
            )
        )


def _run_ncmr_generation_smoke(ncmr_path: Path, export_parquet: bool) -> None:
    with timed_step("fake NCMR generation"):
        make_fake_ncmr(
            FakeNcmrConfig(
                output_path=ncmr_path,
                rows=500,
                scenario=NcmrScenario.BRAKE_FOCUS,
                export_parquet=export_parquet,
                chaos=ChaosConfig(level=ChaosLevel.REALISTIC, export_mode=ExportMode.BOTH),
            )
        )


def _run_ncmr_analysis_smoke(ncmr_path: Path, output_dir: Path, export_parquet: bool) -> None:
    with timed_step("NCMR analysis"):
        analyze_ncmr(ncmr_path, output_dir / "ncmr", export_parquet, ChartMode.CLEAN)


def _run_cluster_smoke(ncmr_path: Path, output_dir: Path, export_parquet: bool) -> None:
    with timed_step("NCMR cluster EDA"):
        cluster_ncmr(
            ncmr_path,
            output_dir / "clusters",
            "department,discrepancy_categories",
            ChartMode.CLEAN,
            2,
            4,
            QUALITY_SEED,
            export_parquet,
        )


def main() -> None:
    APP()


if __name__ == "__main__":
    main()
