"""Typed result records for group factor analysis recovery studies."""

import math
from collections.abc import Mapping
from dataclasses import dataclass, fields
from typing import Literal, Self

import torch

from benchmarks.gfa.design import (
    RECOVERY_SWEEP_NAMES,
    RecoverySweepName,
)
from benchmarks.gfa.fitting import GFAConditionFit
from benchmarks.gfa.recovery.metrics import (
    held_out_prediction_metrics,
    recovery_limits,
    recovery_metrics,
)

_STOP_REASONS = ("interrupted", "converged", "max_iterations")


@dataclass(frozen=True, slots=True)
class GFARecoveryResultRow:
    """Store one flat result row from the GFA recovery study.

    Parameters
    ----------
    benchmark_run_id : str
        Nonempty identifier shared with the benchmark manifest.
    sweep : str
        Experimental factor intentionally varied for this condition.
    repetition : int
        Nonnegative independent simulation index.
    n_samples : int
        Number of training samples.
    observation_dim_per_group : int
        Number of observed dimensions in every group.
    generating_latent_dim : int
        Latent dimensionality of the generating model.
    n_groups : int
        Number of observation groups.
    signal_to_noise_ratio : float
        Target signal-to-noise ratio of every observation unit.
    generating_method : {"gfa"}
        Method used to generate the observations.
    fitted_method : {"gfa"}
        Method fitted to the observations.
    solver : {"cavi"}
        Fitting algorithm. CAVI is coordinate ascent variational inference.
    converged : bool
        Whether the fit met its objective convergence criterion.
    stop_reason : {"interrupted", "converged", "max_iterations"}
        Reason fitting stopped.
    completed_iterations : int
        Nonnegative number of completed solver iterations.
    elbo_decreased : bool
        Whether the evidence lower bound (ELBO) decreased beyond numerical
        tolerance during fitting.
    private_variance_floor_applied : bool
        Whether fitting reached the configured private-variance bound.
    loading_subspace_omission_error : float
        Fraction of the generating loading subspace omitted by the fit.
    loading_subspace_symmetric_error : float
        Symmetric disagreement between generating and fitted loading subspaces.
    offset_relative_error : float
        Relative error of posterior-mean observation offsets.
    noise_variance_relative_error : float
        Relative error of inferred observation-noise variances.
    ard_variance_relative_error : float
        Relative error of aligned automatic relevance determination (ARD)
        variances.
    denoised_signal_r2 : float
        Coefficient of determination, commonly written R-squared, between
        generating and fitted noise-free observation signals.
    denoised_signal_r2_limit : float
        Best population denoised-signal R-squared under the generating model.
    prediction_r2 : float or None
        Held-out leave-group-out R-squared. A one-group condition stores `None`.
    prediction_r2_limit : float or None
        Best population leave-group-out R-squared under the generating model. A
        one-group condition stores `None`.
    prediction_mean_squared_error : float or None
        Held-out leave-group-out mean squared error. A one-group condition stores
        `None`.

    Raises
    ------
    TypeError
        If a field has an incompatible type.
    ValueError
        If an identifier is empty, a count is invalid, a categorical value is
        unsupported, convergence fields disagree, or prediction values are only
        partially present.

    Notes
    -----
    Floating-point values may be non-finite. Preserving those values lets a
    complete study report numerical failures instead of losing the result row.
    """

    benchmark_run_id: str
    sweep: RecoverySweepName
    repetition: int
    n_samples: int
    observation_dim_per_group: int
    generating_latent_dim: int
    n_groups: int
    signal_to_noise_ratio: float
    generating_method: Literal["gfa"]
    fitted_method: Literal["gfa"]
    solver: Literal["cavi"]
    converged: bool
    stop_reason: Literal["interrupted", "converged", "max_iterations"]
    completed_iterations: int
    elbo_decreased: bool
    private_variance_floor_applied: bool
    loading_subspace_omission_error: float
    loading_subspace_symmetric_error: float
    offset_relative_error: float
    noise_variance_relative_error: float
    ard_variance_relative_error: float
    denoised_signal_r2: float
    denoised_signal_r2_limit: float
    prediction_r2: float | None
    prediction_r2_limit: float | None
    prediction_mean_squared_error: float | None

    def __post_init__(self) -> None:
        _validate_nonempty_string("benchmark_run_id", self.benchmark_run_id)
        if not isinstance(self.sweep, str):
            msg = "sweep must be a string."
            raise TypeError(msg)
        if self.sweep not in RECOVERY_SWEEP_NAMES:
            msg = f"sweep must be one of {RECOVERY_SWEEP_NAMES}."
            raise ValueError(msg)

        _validate_nonnegative_integer("repetition", self.repetition)
        for name in (
            "n_samples",
            "observation_dim_per_group",
            "generating_latent_dim",
            "n_groups",
        ):
            _validate_positive_integer(name, getattr(self, name))
        _validate_float("signal_to_noise_ratio", self.signal_to_noise_ratio)
        if (
            not math.isfinite(self.signal_to_noise_ratio)
            or self.signal_to_noise_ratio <= 0
        ):
            msg = "signal_to_noise_ratio must be positive and finite."
            raise ValueError(msg)

        for name in ("generating_method", "fitted_method"):
            if not isinstance(getattr(self, name), str):
                msg = f"{name} must be a string."
                raise TypeError(msg)
            if getattr(self, name) != "gfa":
                msg = f'{name} must be "gfa".'
                raise ValueError(msg)
        if not isinstance(self.solver, str):
            msg = "solver must be a string."
            raise TypeError(msg)
        if self.solver != "cavi":
            msg = 'solver must be "cavi".'
            raise ValueError(msg)
        for name in (
            "converged",
            "elbo_decreased",
            "private_variance_floor_applied",
        ):
            if type(getattr(self, name)) is not bool:
                msg = f"{name} must be a Boolean."
                raise TypeError(msg)
        if not isinstance(self.stop_reason, str):
            msg = "stop_reason must be a string."
            raise TypeError(msg)
        if self.stop_reason not in _STOP_REASONS:
            msg = f"stop_reason must be one of {_STOP_REASONS}."
            raise ValueError(msg)
        if self.converged != (self.stop_reason == "converged"):
            msg = "converged must agree with stop_reason."
            raise ValueError(msg)
        _validate_nonnegative_integer(
            "completed_iterations",
            self.completed_iterations,
        )

        for name in (
            "loading_subspace_omission_error",
            "loading_subspace_symmetric_error",
            "offset_relative_error",
            "noise_variance_relative_error",
            "ard_variance_relative_error",
            "denoised_signal_r2",
            "denoised_signal_r2_limit",
        ):
            _validate_float(name, getattr(self, name))
        prediction_values = (
            self.prediction_r2,
            self.prediction_r2_limit,
            self.prediction_mean_squared_error,
        )
        prediction_missing = tuple(value is None for value in prediction_values)
        if len(set(prediction_missing)) != 1:
            msg = "Prediction values must all be floats or all be None."
            raise ValueError(msg)
        if self.n_groups == 1 and not prediction_missing[0]:
            msg = "One-group conditions must not contain prediction metrics."
            raise ValueError(msg)
        if self.n_groups > 1 and prediction_missing[0]:
            msg = "Multi-group conditions must contain prediction metrics."
            raise ValueError(msg)
        for name, value in zip(
            (
                "prediction_r2",
                "prediction_r2_limit",
                "prediction_mean_squared_error",
            ),
            prediction_values,
            strict=True,
        ):
            if value is not None:
                _validate_float(name, value)

    @classmethod
    def from_dict(cls, value: Mapping[str, str]) -> Self:
        """Construct a result row from one decoded CSV record.

        Parameters
        ----------
        value : mapping of str to str
            String values keyed by the complete result-table schema. Empty
            prediction fields represent `None`.

        Returns
        -------
        GFARecoveryResultRow
            Parsed and validated result row.

        Raises
        ------
        TypeError
            If `value` is not a string-keyed mapping.
        ValueError
            If a required column is missing, an unsupported column is present,
            or a value cannot be parsed according to the schema.
        """
        if not isinstance(value, Mapping) or any(
            not isinstance(key, str) for key in value
        ):
            msg = "value must be a mapping with string keys."
            raise TypeError(msg)
        _validate_result_columns(tuple(value))
        if any(not isinstance(item, str) for item in value.values()):
            msg = "CSV result values must be strings."
            raise TypeError(msg)

        return cls(
            benchmark_run_id=value["benchmark_run_id"],
            sweep=value["sweep"],
            repetition=_parse_integer("repetition", value["repetition"]),
            n_samples=_parse_integer("n_samples", value["n_samples"]),
            observation_dim_per_group=_parse_integer(
                "observation_dim_per_group",
                value["observation_dim_per_group"],
            ),
            generating_latent_dim=_parse_integer(
                "generating_latent_dim",
                value["generating_latent_dim"],
            ),
            n_groups=_parse_integer("n_groups", value["n_groups"]),
            signal_to_noise_ratio=_parse_float(
                "signal_to_noise_ratio",
                value["signal_to_noise_ratio"],
            ),
            generating_method=value["generating_method"],
            fitted_method=value["fitted_method"],
            solver=value["solver"],
            converged=_parse_boolean("converged", value["converged"]),
            stop_reason=value["stop_reason"],
            completed_iterations=_parse_integer(
                "completed_iterations",
                value["completed_iterations"],
            ),
            elbo_decreased=_parse_boolean(
                "elbo_decreased",
                value["elbo_decreased"],
            ),
            private_variance_floor_applied=_parse_boolean(
                "private_variance_floor_applied",
                value["private_variance_floor_applied"],
            ),
            loading_subspace_omission_error=_parse_float(
                "loading_subspace_omission_error",
                value["loading_subspace_omission_error"],
            ),
            loading_subspace_symmetric_error=_parse_float(
                "loading_subspace_symmetric_error",
                value["loading_subspace_symmetric_error"],
            ),
            offset_relative_error=_parse_float(
                "offset_relative_error",
                value["offset_relative_error"],
            ),
            noise_variance_relative_error=_parse_float(
                "noise_variance_relative_error",
                value["noise_variance_relative_error"],
            ),
            ard_variance_relative_error=_parse_float(
                "ard_variance_relative_error",
                value["ard_variance_relative_error"],
            ),
            denoised_signal_r2=_parse_float(
                "denoised_signal_r2",
                value["denoised_signal_r2"],
            ),
            denoised_signal_r2_limit=_parse_float(
                "denoised_signal_r2_limit",
                value["denoised_signal_r2_limit"],
            ),
            prediction_r2=_parse_optional_float(
                "prediction_r2",
                value["prediction_r2"],
            ),
            prediction_r2_limit=_parse_optional_float(
                "prediction_r2_limit",
                value["prediction_r2_limit"],
            ),
            prediction_mean_squared_error=_parse_optional_float(
                "prediction_mean_squared_error",
                value["prediction_mean_squared_error"],
            ),
        )

    def to_dict(self) -> dict[str, object]:
        """Return the flat mapping stored as one result-table row."""
        return {
            "benchmark_run_id": self.benchmark_run_id,
            "sweep": self.sweep,
            "repetition": self.repetition,
            "n_samples": self.n_samples,
            "observation_dim_per_group": self.observation_dim_per_group,
            "generating_latent_dim": self.generating_latent_dim,
            "n_groups": self.n_groups,
            "signal_to_noise_ratio": self.signal_to_noise_ratio,
            "generating_method": self.generating_method,
            "fitted_method": self.fitted_method,
            "solver": self.solver,
            "converged": self.converged,
            "stop_reason": self.stop_reason,
            "completed_iterations": self.completed_iterations,
            "elbo_decreased": self.elbo_decreased,
            "private_variance_floor_applied": self.private_variance_floor_applied,
            "loading_subspace_omission_error": (self.loading_subspace_omission_error),
            "loading_subspace_symmetric_error": (self.loading_subspace_symmetric_error),
            "offset_relative_error": self.offset_relative_error,
            "noise_variance_relative_error": self.noise_variance_relative_error,
            "ard_variance_relative_error": self.ard_variance_relative_error,
            "denoised_signal_r2": self.denoised_signal_r2,
            "denoised_signal_r2_limit": self.denoised_signal_r2_limit,
            "prediction_r2": self.prediction_r2,
            "prediction_r2_limit": self.prediction_r2_limit,
            "prediction_mean_squared_error": self.prediction_mean_squared_error,
        }


_RESULT_COLUMNS = tuple(field.name for field in fields(GFARecoveryResultRow))


def build_recovery_result_row(
    condition_fit: GFAConditionFit,
    *,
    benchmark_run_id: str,
    repetition: int,
) -> GFARecoveryResultRow:
    """Build one persistence-ready row from a fitted recovery condition.

    Parameters
    ----------
    condition_fit : GFAConditionFit
        Fitted recovery condition to summarize.
    benchmark_run_id : str
        Nonempty identifier shared with the benchmark manifest.
    repetition : int
        Nonnegative independent simulation index.

    Returns
    -------
    GFARecoveryResultRow
        Flat result row containing condition, fit, recovery, and prediction
        values.

    Notes
    -----
    Metric calculations remain as tensors until this reporting boundary. Moving
    their stacked values to the central processing unit (CPU) performs one
    explicit device synchronization before conversion to Python floats.
    """
    _validate_nonempty_string("benchmark_run_id", benchmark_run_id)
    _validate_nonnegative_integer("repetition", repetition)

    recovery = recovery_metrics(condition_fit)
    limits = recovery_limits(condition_fit.simulation)
    prediction = held_out_prediction_metrics(condition_fit)
    tensor_values = [
        recovery.loading_subspace_omission_error,
        recovery.loading_subspace_symmetric_error,
        recovery.offset_relative_error,
        recovery.noise_variance_relative_error,
        recovery.ard_variance_relative_error,
        recovery.denoised_signal_r2,
        limits.denoised_signal_r2,
    ]
    if prediction is not None:
        if limits.prediction_r2 is None:
            msg = "A multi-group recovery condition must have a prediction limit."
            raise RuntimeError(msg)
        tensor_values.extend(
            (prediction.r2, limits.prediction_r2, prediction.mean_squared_error)
        )
    # All metric tensors share a dtype and device. Transfer them together so a
    # result row introduces one accelerator synchronization rather than one per field.
    values = torch.stack(tensor_values).detach().cpu().tolist()
    prediction_r2 = values[7] if prediction is not None else None
    prediction_r2_limit = values[8] if prediction is not None else None
    prediction_mean_squared_error = values[9] if prediction is not None else None

    condition = condition_fit.simulation.condition
    status = condition_fit.result.status
    return GFARecoveryResultRow(
        benchmark_run_id=benchmark_run_id,
        sweep=condition.sweep,
        repetition=repetition,
        n_samples=condition.n_samples,
        observation_dim_per_group=condition.observation_dim_per_group,
        generating_latent_dim=condition.generating_latent_dim,
        n_groups=condition.n_groups,
        signal_to_noise_ratio=condition.signal_to_noise_ratio,
        generating_method="gfa",
        fitted_method="gfa",
        solver="cavi",
        converged=status.converged,
        stop_reason=status.stop_reason,
        completed_iterations=status.completed_iterations,
        elbo_decreased=status.elbo_decreased,
        private_variance_floor_applied=status.private_variance_floor_applied,
        loading_subspace_omission_error=values[0],
        loading_subspace_symmetric_error=values[1],
        offset_relative_error=values[2],
        noise_variance_relative_error=values[3],
        ard_variance_relative_error=values[4],
        denoised_signal_r2=values[5],
        denoised_signal_r2_limit=values[6],
        prediction_r2=prediction_r2,
        prediction_r2_limit=prediction_r2_limit,
        prediction_mean_squared_error=prediction_mean_squared_error,
    )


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


def _parse_integer(name: str, value: str) -> int:
    """Parse one integer CSV field with a field-specific error."""
    try:
        return int(value)
    except ValueError as error:
        msg = f"{name} must contain an integer."
        raise ValueError(msg) from error


def _parse_float(name: str, value: str) -> float:
    """Parse one floating-point CSV field with a field-specific error."""
    try:
        return float(value)
    except ValueError as error:
        msg = f"{name} must contain a float."
        raise ValueError(msg) from error


def _parse_optional_float(name: str, value: str) -> float | None:
    """Parse one optional floating-point CSV field."""
    if value == "":
        return None
    return _parse_float(name, value)


def _parse_boolean(name: str, value: str) -> bool:
    """Parse one Boolean CSV field using the writer's explicit spellings."""
    if value == "True":
        return True
    if value == "False":
        return False
    msg = f'{name} must contain "True" or "False".'
    raise ValueError(msg)


def _validate_nonempty_string(name: str, value: object) -> None:
    """Require one nonempty string."""
    if not isinstance(value, str):
        msg = f"{name} must be a string."
        raise TypeError(msg)
    if not value:
        msg = f"{name} must be nonempty."
        raise ValueError(msg)


def _validate_nonnegative_integer(name: str, value: object) -> None:
    """Require one nonnegative integer."""
    if type(value) is not int:
        msg = f"{name} must be an integer."
        raise TypeError(msg)
    if value < 0:
        msg = f"{name} must be nonnegative."
        raise ValueError(msg)


def _validate_positive_integer(name: str, value: object) -> None:
    """Require one positive integer."""
    if type(value) is not int:
        msg = f"{name} must be an integer."
        raise TypeError(msg)
    if value <= 0:
        msg = f"{name} must be positive."
        raise ValueError(msg)


def _validate_float(name: str, value: object) -> None:
    """Require one floating-point value without restricting finiteness."""
    if type(value) is not float:
        msg = f"{name} must be a float."
        raise TypeError(msg)
