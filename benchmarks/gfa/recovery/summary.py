"""Condition-level summaries for group factor analysis recovery studies."""

import math
from collections.abc import Sequence
from itertools import groupby
from statistics import median

import pandas as pd

from benchmarks.gfa.design import RECOVERY_SWEEP_NAMES
from benchmarks.gfa.recovery.results import GFARecoveryResultRow

_CONDITION_FIELDS = (
    "benchmark_run_id",
    "sweep",
    "n_samples",
    "observation_dim_per_group",
    "generating_latent_dim",
    "n_groups",
    "signal_to_noise_ratio",
    "generating_method",
    "fitted_method",
    "solver",
)
_METRIC_FIELDS = (
    "loading_subspace_omission_error",
    "loading_subspace_symmetric_error",
    "offset_relative_error",
    "noise_variance_relative_error",
    "ard_variance_relative_error",
    "denoised_signal_r2",
    "denoised_signal_r2_limit",
    "prediction_r2",
    "prediction_r2_limit",
    "prediction_mean_squared_error",
)
_SWEEP_ORDER = {sweep: index for index, sweep in enumerate(RECOVERY_SWEEP_NAMES)}


def summarize_recovery_results(
    rows: Sequence[GFARecoveryResultRow],
) -> pd.DataFrame:
    """Aggregate repeated GFA recovery results by experimental condition.

    Parameters
    ----------
    rows : sequence of GFARecoveryResultRow
        Result rows from one benchmark run. Every condition must contain the
        same contiguous repetition indices beginning at zero.

    Returns
    -------
    pandas.DataFrame
        One row per recovery condition in canonical sweep and sweep-value order.
        The table retains complete condition metadata, fit-diagnostic counts,
        iteration ranges, and each metric's mean and standard error of the mean
        (SEM). Inapplicable one-group prediction summaries are missing (`NaN`).

    Raises
    ------
    TypeError
        If `rows` is not a sequence of recovery result rows.
    ValueError
        If rows are empty, mix benchmark runs, duplicate a repetition, or do not
        contain the same complete repetition set for every condition.

    Notes
    -----
    SEM uses the sample standard deviation with one degree of freedom. It is
    therefore non-finite when only one repetition is available.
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
        for metric in _METRIC_FIELDS:
            values = pd.Series(
                (getattr(row, metric) for row in condition_rows),
                dtype="float64",
            ).dropna()
            record[f"{metric}_mean"] = (
                float(values.mean()) if not values.empty else math.nan
            )
            record[f"{metric}_standard_error"] = (
                float(values.sem()) if len(values) > 1 else math.nan
            )
        records.append(record)

    return pd.DataFrame.from_records(records)


def _validate_summary_rows(
    rows: Sequence[GFARecoveryResultRow],
) -> tuple[GFARecoveryResultRow, ...]:
    """Require one run with a complete shared repetition set."""
    if not isinstance(rows, Sequence) or isinstance(rows, (str, bytes)):
        msg = "rows must be a sequence of GFARecoveryResultRow objects."
        raise TypeError(msg)
    validated_rows = tuple(rows)
    if not validated_rows:
        msg = "rows must be nonempty."
        raise ValueError(msg)
    if any(not isinstance(row, GFARecoveryResultRow) for row in validated_rows):
        msg = "rows must contain only GFARecoveryResultRow objects."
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


def _condition_identity(row: GFARecoveryResultRow) -> tuple[object, ...]:
    """Return the fields that identify one repeated recovery condition."""
    return tuple(getattr(row, field) for field in _CONDITION_FIELDS)


def _summary_sort_key(row: GFARecoveryResultRow) -> tuple[object, ...]:
    """Order conditions by canonical sweep and controlled value."""
    sweep_value = getattr(row, row.sweep)
    return (
        _SWEEP_ORDER[row.sweep],
        sweep_value,
        *_condition_identity(row)[2:],
        row.repetition,
    )
