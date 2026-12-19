"""Command-line interface for group factor analysis performance studies."""

import argparse
import json
import logging
import os
import tempfile
from pathlib import Path
from typing import Literal

import pandas as pd

from benchmarks._common.design import Sweep
from benchmarks._common.manifest import BenchmarkManifest, save_manifest
from benchmarks._common.persistence import save_summary_csv
from benchmarks.gfa.performance.design import (
    ScalingDesign,
    execution_cases,
    fit_timing_cases,
)
from benchmarks.gfa.performance.execution_comparison import run_execution_comparison
from benchmarks.gfa.performance.fit_timing import run_fit_timing_study
from benchmarks.gfa.performance.precision import run_precision_study
from benchmarks.gfa.performance.scaling import run_scaling_study
from benchmarks.gfa.performance.summary import (
    EXECUTION_COMPARISON_FILES,
    FIT_TIMING_FILES,
    PRECISION_FILES,
    SCALING_FILES,
    build_execution_comparison_artifacts,
    build_fit_timing_artifacts,
    build_precision_artifacts,
    build_scaling_artifacts,
)
from latents.gfa.fitting.solvers import CAVI

_MANIFEST_FILENAME = "manifest.json"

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
        SCALING_FILES[0],
        smoke_help="Check all four sweeps with small workloads and short timing blocks",
    )
    scaling_parser.set_defaults(benchmark_handler=_run_scaling_command)

    fit_timing_parser = study_parsers.add_parser(
        "fit-timing",
        help="Time complete fits on representative workloads",
    )
    _add_report_options(
        fit_timing_parser,
        FIT_TIMING_FILES[0],
        smoke_help="Check the fitting workflow with small workloads and bounded fits",
    )
    fit_timing_parser.set_defaults(benchmark_handler=_run_fit_timing_command)

    execution_parser = study_parsers.add_parser(
        "execution-comparison",
        help="Compare eager and compiled numerical iteration times across devices",
    )
    _add_report_options(
        execution_parser,
        EXECUTION_COMPARISON_FILES[0],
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
        PRECISION_FILES[0],
        smoke_help="Check both precisions on small workloads with bounded fits",
    )
    _add_device_option(precision_parser)
    precision_parser.set_defaults(benchmark_handler=_run_precision_command)


def _add_report_options(
    parser: argparse.ArgumentParser, filename: str, *, smoke_help: str
) -> None:
    """Add options for running a study or publishing an archived report."""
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
    parser.add_argument(
        "--from-report",
        type=Path,
        help="Generate outputs from a completed JSON report without running the study",
    )


def _add_device_option(parser: argparse.ArgumentParser) -> None:
    """Add device selection for a multi-device study."""
    parser.add_argument(
        "--device",
        choices=("cpu", "cuda", "both"),
        help="Devices to measure (default: cpu for --smoke, both for the full run)",
    )


def _run_scaling_command(args: argparse.Namespace) -> None:
    """Publish scaling results from new or archived measurements."""
    report = _read_archived_report(args)
    path = _prepare_report_path(args.output, *SCALING_FILES, _MANIFEST_FILENAME)
    if report is None:
        if args.smoke:
            logger.info("Running the GFA scaling smoke study")
            report = run_scaling_study(
                _smoke_scaling_design(), n_iterations=3, n_blocks=3
            )
        else:
            logger.info("Running the GFA scaling study")
            report = run_scaling_study(ScalingDesign())
    summary, manifest = build_scaling_artifacts(report)
    _save_study_outputs(path, report, summary, manifest)
    logger.info("Saved scaling results to %s", path.parent)


def _run_fit_timing_command(args: argparse.Namespace) -> None:
    """Publish complete-fit timings from new or archived measurements."""
    report = _read_archived_report(args)
    path = _prepare_report_path(args.output, *FIT_TIMING_FILES, _MANIFEST_FILENAME)
    if report is None:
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
    summary, manifest = build_fit_timing_artifacts(report)
    _save_study_outputs(path, report, summary, manifest)
    logger.info("Saved complete-fit timings to %s", path.parent)


def _run_execution_comparison_command(args: argparse.Namespace) -> None:
    """Publish execution comparison results from new or archived measurements."""
    report = _read_archived_report(args)
    path = _prepare_report_path(
        args.output, *EXECUTION_COMPARISON_FILES, _MANIFEST_FILENAME
    )
    if report is None:
        devices = _selected_devices(args)
        cases = tuple(
            case for case in execution_cases(smoke=args.smoke) if case.device in devices
        )
        if args.smoke:
            report = run_execution_comparison(cases, n_iterations=3, n_blocks=2)
        else:
            report = run_execution_comparison(cases)
    summary, manifest = build_execution_comparison_artifacts(report)
    _save_study_outputs(path, report, summary, manifest)
    logger.info("Saved execution comparison to %s", path.parent)


def _run_precision_command(args: argparse.Namespace) -> None:
    """Publish precision results from new or archived fits."""
    report = _read_archived_report(args)
    path = _prepare_report_path(args.output, *PRECISION_FILES, _MANIFEST_FILENAME)
    if report is None:
        report = run_precision_study(devices=_selected_devices(args), smoke=args.smoke)
    summary, manifest = build_precision_artifacts(report)
    _save_study_outputs(path, report, summary, manifest)
    logger.info("Saved precision results to %s", path.parent)


def _read_archived_report(args: argparse.Namespace) -> dict[str, object] | None:
    """Read a completed report or select a new run when no report is supplied."""
    if args.from_report is None:
        return None
    if args.smoke or getattr(args, "device", None) is not None:
        msg = "--from-report cannot be combined with --smoke or --device."
        raise ValueError(msg)
    return json.loads(args.from_report.read_text(encoding="utf-8"))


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


def _prepare_report_path(directory: Path, filename: str, *companion_files: str) -> Path:
    """Check that all output paths are available before timing begins."""
    for name in (filename, *companion_files):
        path = directory / name
        if path.exists() or path.is_symlink():
            msg = f"Report already exists at {path}. Choose a new run directory."
            raise FileExistsError(msg)
    directory.mkdir(parents=True, exist_ok=True)
    return directory / filename


def _save_study_outputs(
    path: Path,
    report: dict[str, object],
    summary: pd.DataFrame,
    manifest: BenchmarkManifest,
) -> None:
    """Publish the raw report, summary, and manifest in one run directory."""
    directory = path.parent
    _, summary_name = manifest.result_files
    # Different performance commands share a manifest name. Claim the directory
    # during publication so their output files cannot be mixed.
    publishing = directory / ".publishing"
    publishing.mkdir()
    try:
        _prepare_report_path(directory, path.name, summary_name, _MANIFEST_FILENAME)
        _save_report(path, report)
        save_summary_csv(directory / summary_name, summary)
        save_manifest(manifest, directory / _MANIFEST_FILENAME)
    finally:
        publishing.rmdir()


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
