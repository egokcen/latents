"""Shared command-line options for group factor analysis studies."""

import argparse
from pathlib import Path


def add_study_options(parser: argparse.ArgumentParser) -> None:
    """Add the shared options for running a scientific study.

    Parameters
    ----------
    parser : argparse.ArgumentParser
        Study subparser to receive output, smoke-run, and execution options.
    """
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


def _positive_integer(value: str) -> int:
    """Parse one positive command-line integer."""
    parsed = int(value)
    if parsed <= 0:
        msg = "value must be a positive integer"
        raise argparse.ArgumentTypeError(msg)
    return parsed
