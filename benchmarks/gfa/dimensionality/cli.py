"""Command-line interface for the GFA dimensionality study."""

import argparse
import logging
from pathlib import Path

import torch

from benchmarks._common.provenance import (
    collect_environment_provenance,
    collect_source_provenance,
)
from benchmarks.gfa.design import DimensionalityDesign
from benchmarks.gfa.dimensionality.execution import run_dimensionality_study
from latents.gfa.fitting.solvers import CAVI

logger = logging.getLogger(__name__)


def register(study_parsers: argparse._SubParsersAction) -> None:
    """Register the dimensionality-study command.

    Parameters
    ----------
    study_parsers : argparse._SubParsersAction
        Subparser collection beneath the GFA command.
    """
    parser = study_parsers.add_parser(
        "dimensionality",
        help="Run the GFA dimensionality study",
    )
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="Run directory for the manifest, fragments, and final result",
    )
    parser.add_argument(
        "--run-id",
        default=None,
        help="Run identifier (default: output directory name)",
    )
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="Run a compact diagnostic design instead of the full study",
    )
    parser.add_argument(
        "--workers",
        type=_positive_integer,
        default=1,
        help="Number of local worker processes (default: 1)",
    )
    parser.add_argument(
        "--threads-per-worker",
        type=_positive_integer,
        default=1,
        help="PyTorch threads available to each worker (default: 1)",
    )
    parser.add_argument(
        "--dtype",
        choices=("float32", "float64"),
        default="float64",
        help="Floating-point data type (default: float64)",
    )
    parser.add_argument(
        "--device",
        default="cpu",
        help="PyTorch device (default: cpu)",
    )
    parser.add_argument(
        "--execution",
        choices=("eager", "compiled"),
        default="eager",
        help="CAVI numerical execution mode (default: eager)",
    )
    parser.set_defaults(benchmark_handler=run)


def run(args: argparse.Namespace) -> None:
    """Execute a dimensionality study from parsed command-line arguments.

    Parameters
    ----------
    args : argparse.Namespace
        Parsed dimensionality command arguments.
    """
    run_directory = args.output
    benchmark_run_id = args.run_id or run_directory.name
    if not benchmark_run_id:
        msg = "A run identifier is required when output has no directory name."
        raise ValueError(msg)

    dtype = {"float32": torch.float32, "float64": torch.float64}[args.dtype]
    device = torch.device(args.device)
    solver = CAVI(execution=args.execution)
    design = _smoke_dimensionality_design() if args.smoke else DimensionalityDesign()
    logger.info(
        "Running GFA dimensionality study %s with %d worker(s)",
        benchmark_run_id,
        args.workers,
    )
    rows = run_dimensionality_study(
        design,
        run_directory=run_directory,
        benchmark_run_id=benchmark_run_id,
        source=collect_source_provenance(),
        environment=collect_environment_provenance(device=device),
        solver=solver,
        n_workers=args.workers,
        threads_per_worker=args.threads_per_worker,
        dtype=dtype,
        device=device,
    )
    logger.info(
        "Validated %d dimensionality results and their condition summary in %s",
        len(rows),
        run_directory,
    )


def _smoke_dimensionality_design() -> DimensionalityDesign:
    """Return a compact design that exercises the dimensionality grid.

    The design is intended to validate benchmark execution and persistence, not
    to support scientific conclusions. It evaluates four sample-count and
    signal-to-noise-ratio combinations with one independent repetition.
    """
    return DimensionalityDesign(
        n_samples=(50, 100),
        signal_to_noise_ratio=(0.3, 1.0),
        group_dims=(4,),
        generating_latent_dim=2,
        fitted_latent_dim=3,
        n_repetitions=1,
        base_seed=42,
    )


def _positive_integer(value: str) -> int:
    """Parse one positive command-line integer."""
    parsed = int(value)
    if parsed <= 0:
        msg = "value must be a positive integer"
        raise argparse.ArgumentTypeError(msg)
    return parsed
