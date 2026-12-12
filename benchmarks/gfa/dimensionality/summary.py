"""Condition-level summaries for dimensionality-recovery studies."""

import math
from collections.abc import Sequence
from itertools import groupby
from statistics import median

import pandas as pd

from benchmarks.gfa.dimensionality.results import GFADimensionalityResultRow

_CONDITION_FIELDS = (
    "benchmark_run_id",
    "n_samples",
    "observation_dim",
    "signal_to_noise_ratio",
    "generating_latent_dim",
    "fitted_latent_dim",
    "generating_method",
    "fitted_method",
    "solver",
    "analysis_method",
    "shared_variance_threshold",
    "signal_to_noise_ratio_threshold",
)
_METRIC_FIELDS = (
    "dimensionality_error",
    "estimated_signal_to_noise_ratio",
    "generating_energy_outside_fitted_fraction",
    "fitted_energy_outside_generating_fraction",
    "loading_subspace_symmetric_error",
)
_DIMENSIONALITY_OUTCOMES = ("underestimated", "exact", "overestimated")


def summarize_dimensionality_results(
    rows: Sequence[GFADimensionalityResultRow],
) -> pd.DataFrame:
    """Aggregate repeated dimensionality results by grid condition.

    Parameters
    ----------
    rows : sequence of GFADimensionalityResultRow
        Result rows from one benchmark run. Every condition must contain the
        same contiguous repetition indices beginning at zero.

    Returns
    -------
    pandas.DataFrame
        One row per sample-count and signal-to-noise-ratio condition. The table
        retains condition metadata, fit-diagnostic counts, dimensionality-outcome
        counts, iteration ranges, and each continuous metric's mean and standard
        error of the mean (SEM). The fitted energy fraction uses only fits
        with positive selected loading energy, counted in
        `n_fits_with_fitted_loading_energy`.

    Raises
    ------
    TypeError
        If `rows` is not a sequence of dimensionality-result rows.
    ValueError
        If rows are empty, mix benchmark runs, duplicate a repetition, or do not
        contain the same complete repetition set for every condition.

    Notes
    -----
    SEM uses the sample standard deviation with one degree of freedom. It is
    therefore missing (NaN) when fewer than two values contribute.
    """
    validated_rows = _validate_summary_rows(rows)
    ordered_rows = sorted(validated_rows, key=_summary_sort_key)

    records = []
    for _, grouped_rows in groupby(ordered_rows, key=_condition_identity):
        condition_rows = tuple(grouped_rows)
        first = condition_rows[0]
        record = {field: getattr(first, field) for field in _CONDITION_FIELDS}
        record.update(
            {
                "n_repetitions": len(condition_rows),
                "n_converged": sum(row.converged for row in condition_rows),
                "n_elbo_decreased": sum(row.elbo_decreased for row in condition_rows),
                "n_private_variance_floor_applied": sum(
                    row.private_variance_floor_applied for row in condition_rows
                ),
                "completed_iterations_median": float(
                    median(row.completed_iterations for row in condition_rows)
                ),
                "completed_iterations_min": min(
                    row.completed_iterations for row in condition_rows
                ),
                "completed_iterations_max": max(
                    row.completed_iterations for row in condition_rows
                ),
            }
        )
        for outcome in _DIMENSIONALITY_OUTCOMES:
            record[f"n_{outcome}"] = sum(
                row.dimensionality_outcome == outcome for row in condition_rows
            )
        for metric in _METRIC_FIELDS:
            values = pd.Series(
                (getattr(row, metric) for row in condition_rows),
                dtype="float64",
            ).dropna()
            if metric == "fitted_energy_outside_generating_fraction":
                record["n_fits_with_fitted_loading_energy"] = len(values)
            record[f"{metric}_mean"] = (
                float(values.mean()) if not values.empty else math.nan
            )
            record[f"{metric}_standard_error"] = (
                float(values.sem()) if len(values) > 1 else math.nan
            )
        records.append(record)

    return pd.DataFrame.from_records(records)


def _validate_summary_rows(
    rows: Sequence[GFADimensionalityResultRow],
) -> tuple[GFADimensionalityResultRow, ...]:
    """Require one run with a complete shared repetition set."""
    if not isinstance(rows, Sequence) or isinstance(rows, (str, bytes)):
        msg = "rows must be a sequence of GFADimensionalityResultRow objects."
        raise TypeError(msg)
    validated_rows = tuple(rows)
    if not validated_rows:
        msg = "rows must be nonempty."
        raise ValueError(msg)
    if any(not isinstance(row, GFADimensionalityResultRow) for row in validated_rows):
        msg = "rows must contain only GFADimensionalityResultRow objects."
        raise TypeError(msg)

    benchmark_run_ids = {row.benchmark_run_id for row in validated_rows}
    if len(benchmark_run_ids) != 1:
        msg = "rows must belong to one benchmark run."
        raise ValueError(msg)

    repetitions_by_condition: dict[tuple[object, ...], set[int]] = {}
    for row in validated_rows:
        identity = _condition_identity(row)
        repetitions = repetitions_by_condition.setdefault(identity, set())
        if row.repetition in repetitions:
            msg = "rows contain a duplicate condition repetition."
            raise ValueError(msg)
        repetitions.add(row.repetition)

    largest_repetition = max(row.repetition for row in validated_rows)
    expected_repetitions = set(range(largest_repetition + 1))
    if any(
        repetitions != expected_repetitions
        for repetitions in repetitions_by_condition.values()
    ):
        msg = "Every condition must contain the same contiguous repetition set."
        raise ValueError(msg)
    return validated_rows


def _condition_identity(row: GFADimensionalityResultRow) -> tuple[object, ...]:
    """Return the fields that identify one repeated grid condition."""
    return tuple(getattr(row, field) for field in _CONDITION_FIELDS)


def _summary_sort_key(row: GFADimensionalityResultRow) -> tuple[object, ...]:
    """Order conditions by sample count, signal-to-noise ratio, and repetition."""
    return (
        row.n_samples,
        row.signal_to_noise_ratio,
        *_condition_identity(row),
        row.repetition,
    )
