"""Command-line interface for group factor analysis performance studies."""

import argparse
import json
import logging
import os
import tempfile
from pathlib import Path

from benchmarks._common.design import Sweep
from benchmarks.gfa.performance.design import ScalingDesign
from benchmarks.gfa.performance.scaling import run_scaling_study

_SCALING_REPORT_FILENAME = "scaling.json"

logger = logging.getLogger(__name__)


def register(study_parsers: argparse._SubParsersAction) -> None:
    """Register the numerical scaling study command.

    Parameters
    ----------
    study_parsers : argparse._SubParsersAction
        Subparser collection beneath the group factor analysis command.
    """
    parser = study_parsers.add_parser(
        "scaling",
        help="Measure how numerical iteration time scales with workload size",
    )
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help=f"Run directory for {_SCALING_REPORT_FILENAME}",
    )
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="Check all four sweeps with small workloads and short timing blocks",
    )
    parser.set_defaults(benchmark_handler=_run_scaling_command)


def _run_scaling_command(args: argparse.Namespace) -> None:
    """Run the selected design and publish its completed report."""
    path = args.output / _SCALING_REPORT_FILENAME
    if path.exists() or path.is_symlink():
        msg = f"Scaling report already exists at {path}. Choose a new run directory."
        raise FileExistsError(msg)
    path.parent.mkdir(parents=True, exist_ok=True)

    if args.smoke:
        logger.info("Running the GFA scaling smoke study")
        report = run_scaling_study(_smoke_scaling_design(), n_iterations=3, n_blocks=3)
    else:
        logger.info("Running the GFA scaling study")
        report = run_scaling_study(ScalingDesign())

    _save_scaling_report(path, report)
    logger.info("Saved scaling results to %s", path)


def _smoke_scaling_design() -> ScalingDesign:
    """Exercise each sweep on both sides of a small shared baseline."""
    return ScalingDesign(
        n_samples=Sweep(64, (32, 64, 96)),
        observation_dim=Sweep(24, (12, 24, 36)),
        fitted_latent_dim=Sweep(4, (2, 4, 6)),
        n_groups=Sweep(3, (1, 3, 6)),
        generating_latent_dim=2,
    )


def _save_scaling_report(path: Path, report: dict[str, object]) -> None:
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
