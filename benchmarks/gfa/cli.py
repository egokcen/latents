"""Command-line interface for group factor analysis benchmarks."""

import argparse
import logging
from pathlib import Path

from joblib import Parallel, delayed
from tqdm import tqdm

from benchmarks.gfa.recovery import cli as recovery_cli

_RUNTIME_SWEEPS = ("n_samples", "y_dim_per_group", "x_dim", "n_groups")
_DEFAULT_OUTPUT_DIRECTORY = Path(__file__).parents[1] / "results" / "gfa"

logger = logging.getLogger(__name__)


def register(method_parsers: argparse._SubParsersAction) -> None:
    """Register group factor analysis benchmark commands.

    Parameters
    ----------
    method_parsers : argparse._SubParsersAction
        Model-level subparser collection from the repository benchmark parser.
    """
    gfa_parser = method_parsers.add_parser(
        "gfa",
        help="Run group factor analysis benchmarks",
    )
    study_parsers = gfa_parser.add_subparsers(dest="study", required=True)
    recovery_cli.register(study_parsers)
    _register_runtime(study_parsers)
    _register_dimensionality(study_parsers)


def _register_runtime(study_parsers: argparse._SubParsersAction) -> None:
    """Register the legacy runtime-scaling command during its migration."""
    parser = study_parsers.add_parser(
        "runtime",
        help="Run runtime scaling benchmarks",
    )
    sweep_group = parser.add_mutually_exclusive_group(required=True)
    sweep_group.add_argument(
        "--sweep",
        choices=_RUNTIME_SWEEPS,
        help="Run one runtime sweep",
    )
    sweep_group.add_argument(
        "--all",
        action="store_true",
        help="Run every runtime sweep",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=1,
        help="Number of local worker processes (default: 1)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=_DEFAULT_OUTPUT_DIRECTORY,
        help="Output directory (default: benchmarks/results/gfa)",
    )
    parser.set_defaults(benchmark_handler=_run_runtime_command)


def _register_dimensionality(study_parsers: argparse._SubParsersAction) -> None:
    """Register the legacy dimensionality command during its migration."""
    parser = study_parsers.add_parser(
        "dimensionality",
        help="Run dimensionality recovery benchmarks",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=1,
        help="Number of local worker processes (default: 1)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=_DEFAULT_OUTPUT_DIRECTORY,
        help="Output directory (default: benchmarks/results/gfa)",
    )
    parser.set_defaults(benchmark_handler=_run_dimensionality_command)


def _run_runtime_command(args: argparse.Namespace) -> None:
    """Run the requested legacy runtime sweep or sweeps."""
    sweeps = _RUNTIME_SWEEPS if args.all else (args.sweep,)
    run_runtime(sweeps, args.workers, args.output)


def _run_dimensionality_command(args: argparse.Namespace) -> None:
    """Run the legacy dimensionality recovery study."""
    run_dimensionality(args.workers, args.output)


def run_runtime(
    sweeps: tuple[str, ...],
    workers: int,
    output_directory: Path,
) -> None:
    """Run the requested legacy runtime sweeps.

    Parameters
    ----------
    sweeps : tuple of str
        Runtime factors to vary.
    workers : int
        Number of local worker processes.
    output_directory : pathlib.Path
        Directory receiving runtime result files.
    """
    for sweep_name in sweeps:
        _run_runtime_sweep(sweep_name, workers, output_directory)


def run_dimensionality(workers: int, output_directory: Path) -> None:
    """Run the legacy dimensionality recovery study.

    Parameters
    ----------
    workers : int
        Number of local worker processes.
    output_directory : pathlib.Path
        Directory receiving dimensionality result files.
    """
    # Delay these legacy imports so their NumPy-era data dependencies do not
    # prevent migrated benchmark commands from using the repository CLI.
    from benchmarks.gfa import dimensionality
    from benchmarks.gfa.config import DIMENSIONALITY_CONFIG

    config = DIMENSIONALITY_CONFIG
    logger.info("Running dimensionality benchmark with %d workers", workers)

    results_and_warnings = list(
        tqdm(
            Parallel(n_jobs=workers, return_as="generator")(
                delayed(dimensionality.run_single_run)(config, run_index)
                for run_index in range(config.n_runs)
            ),
            total=config.n_runs,
            desc="dimensionality",
        )
    )
    all_results = []
    all_warnings = []
    for results, warnings in results_and_warnings:
        all_results.extend(results)
        all_warnings.extend(warnings)
    if all_warnings:
        logger.warning("%d fits had issues", len(all_warnings))
        for warning in all_warnings:
            logger.warning(
                "n_samples=%s, snr=%s, run=%s: %s",
                warning["n_samples"],
                warning["snr"],
                warning["run_idx"],
                warning["issues"],
            )

    dimensionality_directory = output_directory / "dimensionality"
    dimensionality_directory.mkdir(parents=True, exist_ok=True)
    result_path = dimensionality_directory / "n_samples_snr.csv"
    dimensionality.aggregate_results(all_results).to_csv(result_path, index=False)
    logger.info("Saved results to %s", result_path)


def _run_runtime_sweep(
    sweep_name: str,
    n_workers: int,
    output_directory: Path,
) -> None:
    """Run one legacy runtime scaling sweep."""
    # Delay these legacy imports for the same migration boundary described in
    # `run_dimensionality`.
    from benchmarks.gfa import runtime
    from benchmarks.gfa.config import RUNTIME_CONFIG

    config = RUNTIME_CONFIG
    sweep_values = config.get_sweep_config(sweep_name).values
    logger.info(
        "Running runtime/%s with %d workers and values %s",
        sweep_name,
        n_workers,
        sweep_values,
    )

    results_and_warnings = list(
        tqdm(
            Parallel(n_jobs=n_workers, return_as="generator")(
                delayed(runtime.run_single_run)(config, sweep_name, run_index)
                for run_index in range(config.n_runs)
            ),
            total=config.n_runs,
            desc=f"runtime/{sweep_name}",
        )
    )
    all_results = []
    all_warnings = []
    for results, warnings in results_and_warnings:
        all_results.extend(results)
        all_warnings.extend(warnings)
    if all_warnings:
        logger.warning("%d fits had issues", len(all_warnings))
        for warning in all_warnings:
            logger.warning(
                "%s=%s, run=%s: %s",
                warning["sweep_name"],
                warning["sweep_value"],
                warning["run_idx"],
                warning["issues"],
            )

    runtime_directory = output_directory / "runtime"
    runtime_directory.mkdir(parents=True, exist_ok=True)
    result_path = runtime_directory / f"{sweep_name}.csv"
    runtime.aggregate_results(all_results).to_csv(result_path, index=False)
    logger.info("Saved results to %s", result_path)
