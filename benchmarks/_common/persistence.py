"""File persistence shared by benchmark studies."""

import os
import tempfile
from pathlib import Path

import pandas as pd


def save_summary_csv(path: str | os.PathLike[str], summary: pd.DataFrame) -> None:
    """Atomically write a benchmark summary as comma-separated values (CSV).

    Parameters
    ----------
    path : str or PathLike
        Destination file. Its parent directory must already exist.
    summary : pandas.DataFrame
        Nonempty table to write in column order, omitting the DataFrame index.

    Raises
    ------
    TypeError
        If `summary` has an incompatible type.
    ValueError
        If `summary` is empty.
    OSError
        If the filesystem prevents reading, writing, or replacing the file.

    Notes
    -----
    The temporary file is written beside the destination so replacement happens
    within one filesystem. Identical contents keep the existing file in place.
    A failed write or replacement preserves an existing destination.
    """
    if not isinstance(summary, pd.DataFrame):
        msg = "summary must be a pandas DataFrame."
        raise TypeError(msg)
    if summary.empty:
        msg = "summary must be nonempty."
        raise ValueError(msg)

    destination = Path(path)
    file_descriptor, temporary_path = tempfile.mkstemp(
        dir=destination.parent,
        prefix=f".{destination.name}.",
        suffix=".tmp",
    )
    os.close(file_descriptor)
    temporary = Path(temporary_path)
    try:
        summary.to_csv(temporary, index=False, lineterminator="\n")
        if destination.exists() and destination.read_bytes() == temporary.read_bytes():
            return
        os.replace(temporary, destination)
    finally:
        temporary.unlink(missing_ok=True)
