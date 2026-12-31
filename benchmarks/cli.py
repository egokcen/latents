"""Repository command-line interface for running benchmarks."""

import argparse
import logging
from collections.abc import Sequence

from benchmarks.gfa import cli as gfa_cli


def build_parser() -> argparse.ArgumentParser:
    """Construct the repository benchmark argument parser.

    Returns
    -------
    argparse.ArgumentParser
        Parser containing every available model and study command.
    """
    parser = argparse.ArgumentParser(
        prog="python -m benchmarks",
        description="Run Latents benchmarks",
    )
    method_parsers = parser.add_subparsers(dest="method", required=True)
    gfa_cli.register(method_parsers)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Parse benchmark arguments and execute the selected study.

    Parameters
    ----------
    argv : sequence of str, optional
        Command-line arguments excluding the executable name. By default,
        arguments are read from :data:`sys.argv`.

    Returns
    -------
    int
        Zero after successful execution.
    """
    args = build_parser().parse_args(argv)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
        datefmt="%H:%M:%S",
    )
    args.benchmark_handler(args)
    return 0
