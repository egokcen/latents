"""Persistence and merging for group factor analysis recovery results."""

import csv
import os
import tempfile
from collections.abc import Sequence
from dataclasses import fields
from pathlib import Path

import pandas as pd

from benchmarks.gfa.design import (
    RECOVERY_SWEEP_NAMES,
    RecoveryDesign,
    RecoverySweepName,
    recovery_conditions,
)
from benchmarks.gfa.recovery.results import GFARecoveryResultRow

_RESULT_COLUMNS = tuple(field.name for field in fields(GFARecoveryResultRow))
_RecoveryResultIdentity = tuple[
    RecoverySweepName,
    int,
    int,
    int,
    int,
    int,
    float,
]


def save_recovery_summary(
    path: str | os.PathLike[str],
    summary: pd.DataFrame,
) -> None:
    """Atomically write a condition-level recovery summary as CSV.

    Parameters
    ----------
    path : str or PathLike
        Destination CSV file. Its parent directory must already exist.
    summary : pandas.DataFrame
        Nonempty condition-level table produced by
        :func:`~benchmarks.gfa.recovery.summary.summarize_recovery_results`.

    Raises
    ------
    TypeError
        If `summary` is not a pandas data frame.
    ValueError
        If `summary` is empty.

    Notes
    -----
    The summary is derived from the complete repetition-level results. An
    existing summary is therefore replaced when its contents differ, while an
    identical file is left untouched.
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


def save_recovery_result_fragment(
    path: str | os.PathLike[str],
    rows: Sequence[GFARecoveryResultRow],
) -> None:
    """Atomically write one nonempty recovery-result fragment as CSV.

    Parameters
    ----------
    path : str or PathLike
        Destination CSV file. Its parent directory must already exist.
    rows : sequence of GFARecoveryResultRow
        Result rows from one benchmark run. Worker processes should write
        distinct fragment paths.

    Raises
    ------
    TypeError
        If `rows` is not a sequence of recovery-result rows.
    ValueError
        If `rows` is empty or contains more than one benchmark run identifier.

    Notes
    -----
    The temporary file resides beside the destination so `os.replace` operates
    within one filesystem. Failure before replacement preserves an existing
    destination.
    """
    validated_rows = _validate_fragment_rows(rows)
    destination = Path(path)
    file_descriptor, temporary_path = tempfile.mkstemp(
        dir=destination.parent,
        prefix=f".{destination.name}.",
        suffix=".tmp",
    )
    os.close(file_descriptor)
    try:
        with Path(temporary_path).open("w", encoding="utf-8", newline="") as file:
            writer = csv.DictWriter(
                file,
                fieldnames=_RESULT_COLUMNS,
                lineterminator="\n",
            )
            writer.writeheader()
            writer.writerows(row.to_dict() for row in validated_rows)
        os.replace(temporary_path, destination)
    finally:
        Path(temporary_path).unlink(missing_ok=True)


def load_recovery_result_fragment(
    path: str | os.PathLike[str],
) -> tuple[GFARecoveryResultRow, ...]:
    """Load and validate one recovery-result CSV fragment.

    Parameters
    ----------
    path : str or PathLike
        Result fragment to load.

    Returns
    -------
    tuple of GFARecoveryResultRow
        Nonempty validated rows in file order.

    Raises
    ------
    ValueError
        If the CSV schema or any row is invalid, no rows are present, or rows
        contain more than one benchmark run identifier.
    """
    with Path(path).open("r", encoding="utf-8", newline="") as file:
        reader = csv.DictReader(file)
        if reader.fieldnames is None:
            msg = "Recovery result fragment is missing its header."
            raise ValueError(msg)
        _validate_result_columns(tuple(reader.fieldnames))
        decoded_rows = tuple(reader)

    malformed_rows = (
        None in row or any(value is None for value in row.values())
        for row in decoded_rows
    )
    if any(malformed_rows):
        msg = "Recovery result fragment contains a malformed CSV row."
        raise ValueError(msg)
    rows = tuple(GFARecoveryResultRow.from_dict(row) for row in decoded_rows)
    return _validate_fragment_rows(rows)


def merge_recovery_result_fragments(
    fragment_paths: Sequence[str | os.PathLike[str]],
    *,
    design: RecoveryDesign,
    benchmark_run_id: str,
) -> tuple[GFARecoveryResultRow, ...]:
    """Merge complete recovery-study fragments in deterministic order.

    Parameters
    ----------
    fragment_paths : sequence of str or PathLike
        Nonempty collection of independently written result fragments.
    design : RecoveryDesign
        Complete recovery design that defines the requested work.
    benchmark_run_id : str
        Identifier expected in every result row.

    Returns
    -------
    tuple of GFARecoveryResultRow
        Complete rows ordered by sweep, configured condition, and repetition.

    Raises
    ------
    TypeError
        If an argument has an incompatible type.
    ValueError
        If paths are empty, run identifiers disagree, a result is duplicated or
        unexpected, or requested work is missing.

    Notes
    -----
    This function does not modify or remove its input fragments. Persist the
    returned rows with :func:`save_recovery_result_fragment` after validation.
    """
    validated_paths = _validate_fragment_paths(fragment_paths)
    if not isinstance(design, RecoveryDesign):
        msg = "design must be a RecoveryDesign."
        raise TypeError(msg)
    _validate_nonempty_string("benchmark_run_id", benchmark_run_id)

    rows_by_identity: dict[_RecoveryResultIdentity, GFARecoveryResultRow] = {}
    for path in validated_paths:
        for row in load_recovery_result_fragment(path):
            if row.benchmark_run_id != benchmark_run_id:
                msg = (
                    "Recovery result row benchmark_run_id does not match the "
                    "requested benchmark run."
                )
                raise ValueError(msg)
            identity = _recovery_result_identity(row)
            if identity in rows_by_identity:
                msg = f"Duplicate recovery result for {identity}."
                raise ValueError(msg)
            rows_by_identity[identity] = row

    expected_order = _expected_recovery_result_order(design)
    expected_identities = set(expected_order)
    unexpected = set(rows_by_identity) - expected_identities
    if unexpected:
        msg = (
            f"Recovery result fragments contain unexpected work: {sorted(unexpected)}."
        )
        raise ValueError(msg)
    missing = expected_identities - set(rows_by_identity)
    if missing:
        msg = (
            f"Recovery result fragments are missing requested work: {sorted(missing)}."
        )
        raise ValueError(msg)
    return tuple(rows_by_identity[identity] for identity in expected_order)


def _validate_fragment_paths(
    fragment_paths: Sequence[str | os.PathLike[str]],
) -> tuple[Path, ...]:
    """Require a nonempty sequence of result-fragment paths."""
    if not isinstance(fragment_paths, Sequence) or isinstance(
        fragment_paths,
        (str, bytes),
    ):
        msg = "fragment_paths must be a sequence of paths."
        raise TypeError(msg)
    paths = tuple(Path(path) for path in fragment_paths)
    if not paths:
        msg = "fragment_paths must be nonempty."
        raise ValueError(msg)
    return paths


def _expected_recovery_result_order(
    design: RecoveryDesign,
) -> tuple[_RecoveryResultIdentity, ...]:
    """Return every requested result identity in stable study order."""
    identities = []
    for sweep in RECOVERY_SWEEP_NAMES:
        for condition in recovery_conditions(design, sweep=sweep):
            for repetition in range(design.n_repetitions):
                identities.append(
                    (
                        condition.sweep,
                        repetition,
                        condition.n_samples,
                        condition.observation_dim_per_group,
                        condition.generating_latent_dim,
                        condition.n_groups,
                        condition.signal_to_noise_ratio,
                    )
                )
    return tuple(identities)


def _recovery_result_identity(
    row: GFARecoveryResultRow,
) -> _RecoveryResultIdentity:
    """Return the design fields that uniquely identify one requested fit."""
    return (
        row.sweep,
        row.repetition,
        row.n_samples,
        row.observation_dim_per_group,
        row.generating_latent_dim,
        row.n_groups,
        row.signal_to_noise_ratio,
    )


def _validate_fragment_rows(
    rows: Sequence[GFARecoveryResultRow],
) -> tuple[GFARecoveryResultRow, ...]:
    """Require one nonempty sequence containing rows from one run."""
    if not isinstance(rows, Sequence) or isinstance(rows, (str, bytes)):
        msg = "rows must be a sequence of GFARecoveryResultRow objects."
        raise TypeError(msg)
    validated_rows = tuple(rows)
    if any(not isinstance(row, GFARecoveryResultRow) for row in validated_rows):
        msg = "rows must contain only GFARecoveryResultRow objects."
        raise TypeError(msg)
    if not validated_rows:
        msg = "rows must be nonempty."
        raise ValueError(msg)
    if len({row.benchmark_run_id for row in validated_rows}) != 1:
        msg = "rows must share one benchmark_run_id."
        raise ValueError(msg)
    return validated_rows


def _validate_result_columns(columns: tuple[str, ...]) -> None:
    """Require exactly the supported recovery-result CSV columns."""
    if len(columns) != len(set(columns)):
        msg = "Recovery result fragment contains duplicate columns."
        raise ValueError(msg)
    actual = set(columns)
    expected = set(_RESULT_COLUMNS)
    missing = expected - actual
    unsupported = actual - expected
    if missing:
        msg = f"Recovery result fragment is missing columns: {sorted(missing)}."
        raise ValueError(msg)
    if unsupported:
        msg = (
            "Recovery result fragment contains unsupported columns: "
            f"{sorted(unsupported)}."
        )
        raise ValueError(msg)


def _validate_nonempty_string(name: str, value: object) -> None:
    """Require one nonempty string."""
    if not isinstance(value, str):
        msg = f"{name} must be a string."
        raise TypeError(msg)
    if not value:
        msg = f"{name} must be nonempty."
        raise ValueError(msg)
