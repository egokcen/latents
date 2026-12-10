"""Persistence for group factor analysis (GFA) dimensionality-study results."""

import csv
import os
import tempfile
from collections.abc import Sequence
from dataclasses import fields
from pathlib import Path

import pandas as pd

from benchmarks.gfa.design import DimensionalityDesign, dimensionality_conditions
from benchmarks.gfa.dimensionality.results import GFADimensionalityResultRow

_RESULT_COLUMNS = tuple(field.name for field in fields(GFADimensionalityResultRow))
_DimensionalityResultIdentity = tuple[int, float, int]


def save_dimensionality_summary(
    path: str | os.PathLike[str],
    summary: pd.DataFrame,
) -> None:
    """Atomically write a condition-level dimensionality summary as CSV.

    Parameters
    ----------
    path : str or PathLike
        Destination CSV file. Its parent directory must already exist.
    summary : pandas.DataFrame
        Nonempty condition-level table produced by
        :func:`~benchmarks.gfa.dimensionality.summary.summarize_dimensionality_results`.

    Raises
    ------
    TypeError
        If `summary` is not a pandas data frame.
    ValueError
        If `summary` is empty.

    Notes
    -----
    The summary is derived from complete repetition-level results. An existing
    summary is replaced when its contents differ, while an identical file is left
    untouched.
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


def save_dimensionality_result_fragment(
    path: str | os.PathLike[str],
    rows: Sequence[GFADimensionalityResultRow],
) -> None:
    """Atomically write one dimensionality-result fragment as CSV.

    Parameters
    ----------
    path : str or PathLike
        Destination CSV file. Its parent directory must already exist.
    rows : sequence of GFADimensionalityResultRow
        Nonempty result rows from one benchmark run.

    Raises
    ------
    TypeError
        If `rows` is not a sequence of dimensionality-result rows.
    ValueError
        If `rows` is empty or combines benchmark run identifiers.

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


def load_dimensionality_result_fragment(
    path: str | os.PathLike[str],
) -> tuple[GFADimensionalityResultRow, ...]:
    """Load and validate one dimensionality-result CSV fragment.

    Parameters
    ----------
    path : str or PathLike
        Result fragment to load.

    Returns
    -------
    tuple of GFADimensionalityResultRow
        Nonempty validated rows in file order.

    Raises
    ------
    ValueError
        If the CSV schema or a row is invalid, no rows are present, or rows
        combine benchmark run identifiers.
    """
    with Path(path).open("r", encoding="utf-8", newline="") as file:
        reader = csv.DictReader(file)
        if reader.fieldnames is None:
            msg = "Dimensionality result fragment is missing its header."
            raise ValueError(msg)
        _validate_result_columns(tuple(reader.fieldnames))
        decoded_rows = tuple(reader)

    malformed_rows = (
        None in row or any(value is None for value in row.values())
        for row in decoded_rows
    )
    if any(malformed_rows):
        msg = "Dimensionality result fragment contains a malformed CSV row."
        raise ValueError(msg)
    rows = tuple(GFADimensionalityResultRow.from_dict(row) for row in decoded_rows)
    return _validate_fragment_rows(rows)


def merge_dimensionality_result_fragments(
    fragment_paths: Sequence[str | os.PathLike[str]],
    *,
    design: DimensionalityDesign,
    benchmark_run_id: str,
) -> tuple[GFADimensionalityResultRow, ...]:
    """Merge complete dimensionality fragments in deterministic order.

    Parameters
    ----------
    fragment_paths : sequence of str or PathLike
        Nonempty collection of independently written repetition fragments.
    design : DimensionalityDesign
        Complete study design defining the requested grid and repetitions.
    benchmark_run_id : str
        Identifier expected in every result row.

    Returns
    -------
    tuple of GFADimensionalityResultRow
        Complete rows ordered by configured sample count, configured
        signal-to-noise ratio, and repetition.

    Raises
    ------
    TypeError
        If an argument has an incompatible type.
    ValueError
        If paths are empty, rows conflict with the design or run identifier, a
        result is duplicated or unexpected, or requested work is missing.

    Notes
    -----
    This function does not modify its input fragments. Persist the returned rows
    with :func:`save_dimensionality_result_fragment` after validation.
    """
    validated_paths = _validate_fragment_paths(fragment_paths)
    if not isinstance(design, DimensionalityDesign):
        msg = "design must be a DimensionalityDesign."
        raise TypeError(msg)
    _validate_nonempty_string("benchmark_run_id", benchmark_run_id)

    rows_by_identity: dict[
        _DimensionalityResultIdentity,
        GFADimensionalityResultRow,
    ] = {}
    for path in validated_paths:
        for row in load_dimensionality_result_fragment(path):
            if row.benchmark_run_id != benchmark_run_id:
                msg = (
                    "Dimensionality result row benchmark_run_id does not match "
                    "the requested benchmark run."
                )
                raise ValueError(msg)
            _validate_row_against_design(row, design)
            identity = _dimensionality_result_identity(row)
            if identity in rows_by_identity:
                msg = f"Duplicate dimensionality result for {identity}."
                raise ValueError(msg)
            rows_by_identity[identity] = row

    expected_order = _expected_dimensionality_result_order(design)
    expected_identities = set(expected_order)
    unexpected = set(rows_by_identity) - expected_identities
    if unexpected:
        msg = (
            "Dimensionality result fragments contain unexpected work: "
            f"{sorted(unexpected)}."
        )
        raise ValueError(msg)
    missing = expected_identities - set(rows_by_identity)
    if missing:
        msg = (
            "Dimensionality result fragments are missing requested work: "
            f"{sorted(missing)}."
        )
        raise ValueError(msg)
    return tuple(rows_by_identity[identity] for identity in expected_order)


def _expected_dimensionality_result_order(
    design: DimensionalityDesign,
) -> tuple[_DimensionalityResultIdentity, ...]:
    """Return every requested result identity in stable study order."""
    return tuple(
        (condition.n_samples, condition.signal_to_noise_ratio, repetition)
        for condition in dimensionality_conditions(design)
        for repetition in range(design.n_repetitions)
    )


def _dimensionality_result_identity(
    row: GFADimensionalityResultRow,
) -> _DimensionalityResultIdentity:
    """Return the fields that uniquely identify one requested fit."""
    return (row.n_samples, row.signal_to_noise_ratio, row.repetition)


def _validate_row_against_design(
    row: GFADimensionalityResultRow,
    design: DimensionalityDesign,
) -> None:
    """Require design-wide structural and analysis settings to agree."""
    expected = {
        "observation_dim": design.group_dims[0],
        "generating_latent_dim": design.generating_latent_dim,
        "fitted_latent_dim": design.fitted_latent_dim,
        "analysis_method": design.analysis_method,
        "shared_variance_threshold": design.shared_variance_threshold,
        "signal_to_noise_ratio_threshold": (design.signal_to_noise_ratio_threshold),
    }
    mismatches = tuple(
        name for name, value in expected.items() if getattr(row, name) != value
    )
    if mismatches:
        msg = (
            "Dimensionality result row is incompatible with the study design: "
            f"{mismatches}."
        )
        raise ValueError(msg)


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


def _validate_fragment_rows(
    rows: Sequence[GFADimensionalityResultRow],
) -> tuple[GFADimensionalityResultRow, ...]:
    """Require nonempty rows from one benchmark run."""
    if not isinstance(rows, Sequence) or isinstance(rows, (str, bytes)):
        msg = "rows must be a sequence of GFADimensionalityResultRow objects."
        raise TypeError(msg)
    validated_rows = tuple(rows)
    if any(not isinstance(row, GFADimensionalityResultRow) for row in validated_rows):
        msg = "rows must contain only GFADimensionalityResultRow objects."
        raise TypeError(msg)
    if not validated_rows:
        msg = "rows must be nonempty."
        raise ValueError(msg)
    if len({row.benchmark_run_id for row in validated_rows}) != 1:
        msg = "rows must share one benchmark_run_id."
        raise ValueError(msg)
    return validated_rows


def _validate_result_columns(columns: tuple[str, ...]) -> None:
    """Require exactly the supported dimensionality-result CSV columns."""
    if len(columns) != len(set(columns)):
        msg = "Dimensionality result fragment contains duplicate columns."
        raise ValueError(msg)
    actual = set(columns)
    expected = set(_RESULT_COLUMNS)
    missing = expected - actual
    unsupported = actual - expected
    if missing:
        msg = f"Dimensionality result fragment is missing columns: {sorted(missing)}."
        raise ValueError(msg)
    if unsupported:
        msg = (
            "Dimensionality result fragment contains unsupported columns: "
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
