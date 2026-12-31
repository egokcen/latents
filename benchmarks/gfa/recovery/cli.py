"""Command-line interface for group factor analysis recovery studies."""

import argparse
import logging

import torch

from benchmarks._common.design import Sweep
from benchmarks._common.provenance import (
    collect_environment_provenance,
    collect_source_provenance,
)
from benchmarks.gfa._cli_options import add_study_options
from benchmarks.gfa.recovery.design import RecoveryDesign
from benchmarks.gfa.recovery.execution import run_recovery_study
from latents.gfa.fitting.solvers import CAVI

logger = logging.getLogger(__name__)


def register(study_parsers: argparse._SubParsersAction) -> None:
    """Register the recovery-study command.

    Parameters
    ----------
    study_parsers : argparse._SubParsersAction
        Subparser collection beneath the GFA command.
    """
    parser = study_parsers.add_parser(
        "recovery",
        help="Run the GFA recovery study",
    )
    add_study_options(parser)
    parser.set_defaults(benchmark_handler=run)


def run(args: argparse.Namespace) -> None:
    """Execute a recovery study from parsed command-line arguments.

    Parameters
    ----------
    args : argparse.Namespace
        Parsed recovery command arguments.
    """
    run_directory = args.output
    benchmark_run_id = args.run_id or run_directory.name
    if not benchmark_run_id:
        msg = "A run identifier is required when output has no directory name."
        raise ValueError(msg)

    dtype = {"float32": torch.float32, "float64": torch.float64}[args.dtype]
    device = torch.device(args.device)
    solver = CAVI(execution=args.execution)
    design = _smoke_recovery_design() if args.smoke else RecoveryDesign()
    logger.info(
        "Running GFA recovery study %s with %d worker(s)",
        benchmark_run_id,
        args.workers,
    )
    rows = run_recovery_study(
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
        "Validated %d recovery results and their condition summary in %s",
        len(rows),
        run_directory,
    )


def _smoke_recovery_design() -> RecoveryDesign:
    """Return a compact design that exercises every recovery sweep.

    The design is intended to validate benchmark execution and persistence, not
    to support scientific conclusions. It evaluates two conditions for each of
    the five recovery factors with one independent repetition.
    """
    return RecoveryDesign(
        n_samples=Sweep(100, (50, 100)),
        observation_dim_per_group=Sweep(4, (2, 4)),
        generating_latent_dim=Sweep(2, (1, 2)),
        n_groups=Sweep(2, (1, 2)),
        signal_to_noise_ratio=Sweep(1.0, (0.5, 1.0)),
        group_count_total_observation_dim=4,
        n_repetitions=1,
        held_out_n_samples=50,
        base_seed=42,
    )
