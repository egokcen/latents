"""Command-line interface for group factor analysis performance studies."""

import argparse
import json
import logging
import os
import tempfile
from pathlib import Path
from typing import Literal

from benchmarks._common.design import Sweep
from benchmarks.gfa.performance.design import (
    ScalingDesign,
    execution_cases,
    fit_timing_cases,
)
from benchmarks.gfa.performance.execution_comparison import run_execution_comparison
from benchmarks.gfa.performance.fit_timing import run_fit_timing_study
from benchmarks.gfa.performance.precision import run_precision_study
from benchmarks.gfa.performance.scaling import run_scaling_study
from latents.gfa.fitting.solvers import CAVI

_SCALING_REPORT_FILENAME = "scaling.json"
_FIT_TIMING_REPORT_FILENAME = "fit-timing.json"
_EXECUTION_COMPARISON_REPORT_FILENAME = "execution-comparison.json"
_PRECISION_REPORT_FILENAME = "precision.json"

logger = logging.getLogger(__name__)


def register(study_parsers: argparse._SubParsersAction) -> None:
    """Register commands for computational performance studies.

    Parameters
    ----------
    study_parsers : argparse._SubParsersAction
        Subparser collection beneath the group factor analysis command.
    """
    scaling_parser = study_parsers.add_parser(
        "scaling",
        help="Measure how numerical iteration time scales with workload size",
    )
    _add_report_options(
        scaling_parser,
        _SCALING_REPORT_FILENAME,
        smoke_help="Check all four sweeps with small workloads and short timing blocks",
    )
    scaling_parser.set_defaults(benchmark_handler=_run_scaling_command)

    fit_timing_parser = study_parsers.add_parser(
        "fit-timing",
        help="Time complete fits on representative workloads",
    )
    _add_report_options(
        fit_timing_parser,
        _FIT_TIMING_REPORT_FILENAME,
        smoke_help="Check the fitting workflow with small workloads and bounded fits",
    )
    fit_timing_parser.set_defaults(benchmark_handler=_run_fit_timing_command)

    execution_parser = study_parsers.add_parser(
        "execution-comparison",
        help="Compare eager and compiled numerical iteration times across devices",
    )
    _add_report_options(
        execution_parser,
        _EXECUTION_COMPARISON_REPORT_FILENAME,
        smoke_help="Measure both execution modes on one small workload",
    )
    _add_device_option(execution_parser)
    execution_parser.set_defaults(benchmark_handler=_run_execution_comparison_command)

    precision_parser = study_parsers.add_parser(
        "precision",
        help="Compare fitted results and runtime in single and double precision",
    )
    _add_report_options(
        precision_parser,
        _PRECISION_REPORT_FILENAME,
        smoke_help="Check both precisions on small workloads with bounded fits",
    )
    _add_device_option(precision_parser)
    precision_parser.set_defaults(benchmark_handler=_run_precision_command)


def _add_report_options(
    parser: argparse.ArgumentParser, filename: str, *, smoke_help: str
) -> None:
    """Add the output directory and smoke option for a performance study."""
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help=f"Run directory for {filename}",
    )
    parser.add_argument(
        "--smoke",
        action="store_true",
        help=smoke_help,
    )


def _add_device_option(parser: argparse.ArgumentParser) -> None:
    """Give a multi-device study a common device selection option."""
    parser.add_argument(
        "--device",
        choices=("cpu", "cuda", "both"),
        help="Devices to measure (default: cpu for --smoke, both for the full run)",
    )


def _run_scaling_command(args: argparse.Namespace) -> None:
    """Run the selected design and publish its completed report."""
    path = _prepare_report_path(args.output, _SCALING_REPORT_FILENAME)

    if args.smoke:
        logger.info("Running the GFA scaling smoke study")
        report = run_scaling_study(_smoke_scaling_design(), n_iterations=3, n_blocks=3)
    else:
        logger.info("Running the GFA scaling study")
        report = run_scaling_study(ScalingDesign())

    _save_report(path, report)
    logger.info("Saved scaling results to %s", path)


def _run_fit_timing_command(args: argparse.Namespace) -> None:
    """Run complete-fit timings and publish the completed report."""
    path = _prepare_report_path(args.output, _FIT_TIMING_REPORT_FILENAME)
    cases = fit_timing_cases(smoke=args.smoke)
    if args.smoke:
        logger.info("Running the GFA fit-timing smoke study")
        # Stop after the two iterations that establish the convergence baseline.
        report = run_fit_timing_study(
            cases, n_repetitions=2, solver=CAVI(max_iterations=2)
        )
    else:
        logger.info("Running the GFA fit-timing study")
        report = run_fit_timing_study(cases)

    _save_report(path, report)
    logger.info("Saved complete-fit timings to %s", path)


def _run_execution_comparison_command(args: argparse.Namespace) -> None:
    """Measure the requested execution cases and publish their report."""
    path = _prepare_report_path(args.output, _EXECUTION_COMPARISON_REPORT_FILENAME)
    devices = _selected_devices(args)
    cases = tuple(
        case for case in execution_cases(smoke=args.smoke) if case.device in devices
    )
    if args.smoke:
        report = run_execution_comparison(cases, n_iterations=3, n_blocks=2)
    else:
        report = run_execution_comparison(cases)
    _save_report(path, report)
    logger.info("Saved execution comparison to %s", path)


def _run_precision_command(args: argparse.Namespace) -> None:
    """Compare both fitting precisions and publish their report."""
    path = _prepare_report_path(args.output, _PRECISION_REPORT_FILENAME)
    report = run_precision_study(devices=_selected_devices(args), smoke=args.smoke)
    _save_report(path, report)
    logger.info("Saved precision results to %s", path)


def _selected_devices(args: argparse.Namespace) -> tuple[Literal["cpu", "cuda"], ...]:
    """Default to a local CPU smoke or a same-host CPU and CUDA comparison."""
    device = args.device or ("cpu" if args.smoke else "both")
    return ("cpu", "cuda") if device == "both" else (device,)


def _smoke_scaling_design() -> ScalingDesign:
    """Exercise each sweep on both sides of a small shared baseline."""
    return ScalingDesign(
        n_samples=Sweep(64, (32, 64, 96)),
        observation_dim=Sweep(24, (12, 24, 36)),
        fitted_latent_dim=Sweep(4, (2, 4, 6)),
        n_groups=Sweep(3, (1, 3, 6)),
        generating_latent_dim=2,
    )


def _prepare_report_path(directory: Path, filename: str) -> Path:
    """Check that the report destination is available before timing begins."""
    path = directory / filename
    if path.exists() or path.is_symlink():
        msg = f"Report already exists at {path}. Choose a new run directory."
        raise FileExistsError(msg)
    directory.mkdir(parents=True, exist_ok=True)
    return path


def _save_report(path: Path, report: dict[str, object]) -> None:
    """Publish a complete JSON report in an unused destination."""
    serialized = json.dumps(report, indent=2, allow_nan=False)
    descriptor, temporary_name = tempfile.mkstemp(
        dir=path.parent, prefix=f".{path.name}.", suffix=".tmp"
    )
    temporary_path = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as file:
            file.write(f"{serialized}\n")
        # A hard link publishes the finished file even if another process is writing
        # its own temporary file. An existing destination raises FileExistsError.
        path.hardlink_to(temporary_path)
    finally:
        temporary_path.unlink(missing_ok=True)
