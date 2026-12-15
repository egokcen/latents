"""Command-line interface for group factor analysis benchmarks."""

import argparse

from benchmarks.gfa.dimensionality import cli as dimensionality_cli
from benchmarks.gfa.performance import cli as performance_cli
from benchmarks.gfa.recovery import cli as recovery_cli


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
    dimensionality_cli.register(study_parsers)
    performance_cli.register(study_parsers)
