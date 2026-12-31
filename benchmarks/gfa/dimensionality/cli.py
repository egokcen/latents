"""Command-line interface for the GFA dimensionality study."""

import argparse
import logging

import torch

from benchmarks._common.provenance import (
    collect_environment_provenance,
    collect_source_provenance,
)
from benchmarks.gfa._cli_options import add_study_options
from benchmarks.gfa.dimensionality.design import DimensionalityDesign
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
    add_study_options(parser)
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
