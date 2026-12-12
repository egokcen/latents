"""Typed result records for group factor analysis dimensionality studies."""

import math
from collections.abc import Mapping
from dataclasses import dataclass, fields
from typing import Literal, Self

import torch

from benchmarks.gfa.dimensionality.design import (
    DimensionalityAnalysisMethod,
    DimensionalityDesign,
)
from benchmarks.gfa.dimensionality.metrics import dimensionality_metrics
from benchmarks.gfa.fitting import GFAConditionFit

_STOP_REASONS = ("interrupted", "converged", "max_iterations")
_DIMENSIONALITY_OUTCOMES = ("underestimated", "exact", "overestimated")


@dataclass(frozen=True, slots=True)
class GFADimensionalityResultRow:
    """Store one flat result row from the GFA dimensionality study.

    Parameters
    ----------
    benchmark_run_id : str
        Nonempty identifier shared with the benchmark manifest.
    repetition : int
        Nonnegative independent simulation index.
    n_samples : int
        Number of training samples.
    observation_dim : int
        Number of observed dimensions in the study's single group.
    signal_to_noise_ratio : float
        Target signal-to-noise ratio of every observation unit.
    generating_latent_dim : int
        Latent dimensionality of the generating model.
    fitted_latent_dim : int
        Initial latent dimensionality of the overcomplete fitted model.
    generating_method : {"gfa"}
        Method used to generate the observations.
    fitted_method : {"gfa"}
        Method fitted to the observations.
    solver : {"cavi"}
        Fitting algorithm. CAVI is coordinate ascent variational inference.
    analysis_method : {"posterior_predictive", "posterior_mean"}
        Posterior summary used for dimensionality analysis.
    shared_variance_threshold : float
        Inclusive shared-variance fraction threshold used to select dimensions.
    signal_to_noise_ratio_threshold : float
        Inclusive groupwise signal-to-noise ratio threshold used to select any
        dimensions.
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
    estimated_dimensionality : int
        Number of fitted latent dimensions selected by the analysis.
    dimensionality_error : int
        Estimated dimensionality minus generating dimensionality.
    dimensionality_outcome : {"underestimated", "exact", "overestimated"}
        Categorical interpretation of `dimensionality_error`.
    estimated_signal_to_noise_ratio : float
        Fitted group signal-to-noise ratio used by the analysis.
    generating_energy_outside_fitted_fraction : float
        Fraction of generating loading energy outside the selected fitted span.
    fitted_energy_outside_generating_fraction : float or None
        Fraction of selected fitted loading energy outside the generating span.
        Missing if the selected fitted loadings have zero energy.
    loading_subspace_symmetric_error : float
        Symmetric disagreement between the generating and selected fitted loading
        subspaces.

    Raises
    ------
    TypeError
        If a field has an incompatible type.
    ValueError
        If an identifier is empty, a count or numerical value is invalid, a
        categorical value is unsupported, or related fields disagree.
    """

    benchmark_run_id: str
    repetition: int
    n_samples: int
    observation_dim: int
    signal_to_noise_ratio: float
    generating_latent_dim: int
    fitted_latent_dim: int
    generating_method: Literal["gfa"]
    fitted_method: Literal["gfa"]
    solver: Literal["cavi"]
    analysis_method: DimensionalityAnalysisMethod
    shared_variance_threshold: float
    signal_to_noise_ratio_threshold: float
    converged: bool
    stop_reason: Literal["interrupted", "converged", "max_iterations"]
    completed_iterations: int
    elbo_decreased: bool
    private_variance_floor_applied: bool
    estimated_dimensionality: int
    dimensionality_error: int
    dimensionality_outcome: Literal["underestimated", "exact", "overestimated"]
    estimated_signal_to_noise_ratio: float
    generating_energy_outside_fitted_fraction: float
    fitted_energy_outside_generating_fraction: float | None
    loading_subspace_symmetric_error: float

    def __post_init__(self) -> None:
        _validate_nonempty_string("benchmark_run_id", self.benchmark_run_id)
        _validate_nonnegative_integer("repetition", self.repetition)
        for name in (
            "n_samples",
            "observation_dim",
            "generating_latent_dim",
            "fitted_latent_dim",
        ):
            _validate_positive_integer(name, getattr(self, name))
        if self.fitted_latent_dim <= self.generating_latent_dim:
            msg = "fitted_latent_dim must exceed generating_latent_dim."
            raise ValueError(msg)

        _validate_positive_finite_float(
            "signal_to_noise_ratio",
            self.signal_to_noise_ratio,
        )
        for name in ("generating_method", "fitted_method"):
            _validate_literal(name, getattr(self, name), ("gfa",))
        _validate_literal("solver", self.solver, ("cavi",))
        _validate_literal(
            "analysis_method",
            self.analysis_method,
            ("posterior_predictive", "posterior_mean"),
        )
        _validate_float("shared_variance_threshold", self.shared_variance_threshold)
        if (
            not math.isfinite(self.shared_variance_threshold)
            or not 0 < self.shared_variance_threshold <= 1
        ):
            msg = "shared_variance_threshold must be finite and in (0, 1]."
            raise ValueError(msg)
        _validate_float(
            "signal_to_noise_ratio_threshold",
            self.signal_to_noise_ratio_threshold,
        )
        if (
            not math.isfinite(self.signal_to_noise_ratio_threshold)
            or self.signal_to_noise_ratio_threshold < 0
        ):
            msg = "signal_to_noise_ratio_threshold must be finite and nonnegative."
            raise ValueError(msg)

        for name in (
            "converged",
            "elbo_decreased",
            "private_variance_floor_applied",
        ):
            if type(getattr(self, name)) is not bool:
                msg = f"{name} must be a Boolean."
                raise TypeError(msg)
        _validate_literal("stop_reason", self.stop_reason, _STOP_REASONS)
        if self.converged != (self.stop_reason == "converged"):
            msg = "converged must agree with stop_reason."
            raise ValueError(msg)
        _validate_nonnegative_integer(
            "completed_iterations",
            self.completed_iterations,
        )
        _validate_nonnegative_integer(
            "estimated_dimensionality",
            self.estimated_dimensionality,
        )
        if self.estimated_dimensionality > self.fitted_latent_dim:
            msg = "estimated_dimensionality cannot exceed fitted_latent_dim."
            raise ValueError(msg)
        if type(self.dimensionality_error) is not int:
            msg = "dimensionality_error must be an integer."
            raise TypeError(msg)
        expected_error = self.estimated_dimensionality - self.generating_latent_dim
        if self.dimensionality_error != expected_error:
            msg = "dimensionality_error must match the dimensionality difference."
            raise ValueError(msg)
        _validate_literal(
            "dimensionality_outcome",
            self.dimensionality_outcome,
            _DIMENSIONALITY_OUTCOMES,
        )
        if self.dimensionality_outcome != _dimensionality_outcome(expected_error):
            msg = "dimensionality_outcome must agree with dimensionality_error."
            raise ValueError(msg)

        _validate_nonnegative_finite_float(
            "estimated_signal_to_noise_ratio",
            self.estimated_signal_to_noise_ratio,
        )
        for name in (
            "generating_energy_outside_fitted_fraction",
            "loading_subspace_symmetric_error",
        ):
            _validate_nonnegative_finite_float(name, getattr(self, name))
        if self.fitted_energy_outside_generating_fraction is not None:
            _validate_nonnegative_finite_float(
                "fitted_energy_outside_generating_fraction",
                self.fitted_energy_outside_generating_fraction,
            )
            if self.estimated_dimensionality == 0:
                msg = "Fitted energy fraction must be missing at zero dimensionality."
                raise ValueError(msg)

    @classmethod
    def from_dict(cls, value: Mapping[str, str]) -> Self:
        """Construct a result row from one decoded CSV record.

        Parameters
        ----------
        value : mapping of str to str
            String values keyed by the complete result-table schema.

        Returns
        -------
        GFADimensionalityResultRow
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
            repetition=_parse_integer("repetition", value["repetition"]),
            n_samples=_parse_integer("n_samples", value["n_samples"]),
            observation_dim=_parse_integer(
                "observation_dim",
                value["observation_dim"],
            ),
            signal_to_noise_ratio=_parse_float(
                "signal_to_noise_ratio",
                value["signal_to_noise_ratio"],
            ),
            generating_latent_dim=_parse_integer(
                "generating_latent_dim",
                value["generating_latent_dim"],
            ),
            fitted_latent_dim=_parse_integer(
                "fitted_latent_dim",
                value["fitted_latent_dim"],
            ),
            generating_method=value["generating_method"],
            fitted_method=value["fitted_method"],
            solver=value["solver"],
            analysis_method=value["analysis_method"],
            shared_variance_threshold=_parse_float(
                "shared_variance_threshold",
                value["shared_variance_threshold"],
            ),
            signal_to_noise_ratio_threshold=_parse_float(
                "signal_to_noise_ratio_threshold",
                value["signal_to_noise_ratio_threshold"],
            ),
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
            estimated_dimensionality=_parse_integer(
                "estimated_dimensionality",
                value["estimated_dimensionality"],
            ),
            dimensionality_error=_parse_integer(
                "dimensionality_error",
                value["dimensionality_error"],
            ),
            dimensionality_outcome=value["dimensionality_outcome"],
            estimated_signal_to_noise_ratio=_parse_float(
                "estimated_signal_to_noise_ratio",
                value["estimated_signal_to_noise_ratio"],
            ),
            generating_energy_outside_fitted_fraction=_parse_float(
                "generating_energy_outside_fitted_fraction",
                value["generating_energy_outside_fitted_fraction"],
            ),
            fitted_energy_outside_generating_fraction=_parse_optional_float(
                "fitted_energy_outside_generating_fraction",
                value["fitted_energy_outside_generating_fraction"],
            ),
            loading_subspace_symmetric_error=_parse_float(
                "loading_subspace_symmetric_error",
                value["loading_subspace_symmetric_error"],
            ),
        )

    def to_dict(self) -> dict[str, object]:
        """Return the flat mapping stored as one result-table row."""
        return {field.name: getattr(self, field.name) for field in fields(self)}


_RESULT_COLUMNS = tuple(field.name for field in fields(GFADimensionalityResultRow))


def build_dimensionality_result_row(
    condition_fit: GFAConditionFit,
    *,
    design: DimensionalityDesign,
    benchmark_run_id: str,
    repetition: int,
) -> GFADimensionalityResultRow:
    """Build one persistence-ready row from a fitted dimensionality condition.

    Parameters
    ----------
    condition_fit : GFAConditionFit
        Fitted dimensionality condition to summarize.
    design : DimensionalityDesign
        Study design supplying the analysis method and thresholds.
    benchmark_run_id : str
        Nonempty identifier shared with the benchmark manifest.
    repetition : int
        Nonnegative independent simulation index.

    Returns
    -------
    GFADimensionalityResultRow
        Flat result row containing condition, fit, and dimensionality values.

    Notes
    -----
    Continuous metric tensors are transferred together to the central processing
    unit (CPU), which introduces one explicit accelerator synchronization before
    conversion to Python floats. The discrete dimensionality count requires a
    second scalar transfer.
    """
    _validate_nonempty_string("benchmark_run_id", benchmark_run_id)
    _validate_nonnegative_integer("repetition", repetition)
    metrics = dimensionality_metrics(condition_fit, design=design)
    fitted_snr, generating_outside, fitted_outside, symmetric_error = (
        torch.stack(
            (
                metrics.estimated_signal_to_noise_ratio,
                metrics.generating_energy_outside_fitted_fraction,
                metrics.fitted_energy_outside_generating_fraction,
                metrics.loading_subspace_symmetric_error,
            )
        )
        .detach()
        .cpu()
        .tolist()
    )
    estimated_dimensionality = int(
        metrics.estimated_dimensionality.detach().cpu().item()
    )
    condition = condition_fit.simulation.condition
    if len(condition.group_dims) != 1:
        msg = "The dimensionality result schema requires one observation group."
        raise ValueError(msg)
    status = condition_fit.result.status
    dimensionality_error = estimated_dimensionality - condition.generating_latent_dim
    return GFADimensionalityResultRow(
        benchmark_run_id=benchmark_run_id,
        repetition=repetition,
        n_samples=condition.n_samples,
        observation_dim=condition.group_dims[0],
        signal_to_noise_ratio=condition.signal_to_noise_ratio,
        generating_latent_dim=condition.generating_latent_dim,
        fitted_latent_dim=condition.fitted_latent_dim,
        generating_method="gfa",
        fitted_method="gfa",
        solver="cavi",
        analysis_method=design.analysis_method,
        shared_variance_threshold=design.shared_variance_threshold,
        signal_to_noise_ratio_threshold=design.signal_to_noise_ratio_threshold,
        converged=status.converged,
        stop_reason=status.stop_reason,
        completed_iterations=status.completed_iterations,
        elbo_decreased=status.elbo_decreased,
        private_variance_floor_applied=status.private_variance_floor_applied,
        estimated_dimensionality=estimated_dimensionality,
        dimensionality_error=dimensionality_error,
        dimensionality_outcome=_dimensionality_outcome(dimensionality_error),
        estimated_signal_to_noise_ratio=fitted_snr,
        generating_energy_outside_fitted_fraction=generating_outside,
        fitted_energy_outside_generating_fraction=(
            None if math.isnan(fitted_outside) else fitted_outside
        ),
        loading_subspace_symmetric_error=symmetric_error,
    )


def _dimensionality_outcome(
    dimensionality_error: int,
) -> Literal["underestimated", "exact", "overestimated"]:
    """Classify one signed dimensionality error."""
    if dimensionality_error < 0:
        return "underestimated"
    if dimensionality_error > 0:
        return "overestimated"
    return "exact"


def _validate_result_columns(columns: tuple[str, ...]) -> None:
    """Require exactly the dimensionality result schema."""
    if set(columns) != set(_RESULT_COLUMNS):
        missing = sorted(set(_RESULT_COLUMNS) - set(columns))
        unsupported = sorted(set(columns) - set(_RESULT_COLUMNS))
        msg = f"Invalid result columns; missing={missing}, unsupported={unsupported}."
        raise ValueError(msg)


def _validate_literal(name: str, value: object, supported: tuple[str, ...]) -> None:
    """Require one supported string value."""
    if not isinstance(value, str):
        msg = f"{name} must be a string."
        raise TypeError(msg)
    if value not in supported:
        msg = f"{name} must be one of {supported}."
        raise ValueError(msg)


def _validate_nonempty_string(name: str, value: object) -> None:
    """Require a nonempty string."""
    if not isinstance(value, str):
        msg = f"{name} must be a string."
        raise TypeError(msg)
    if not value:
        msg = f"{name} must be nonempty."
        raise ValueError(msg)


def _validate_nonnegative_integer(name: str, value: object) -> None:
    """Require a nonnegative integer."""
    if type(value) is not int:
        msg = f"{name} must be an integer."
        raise TypeError(msg)
    if value < 0:
        msg = f"{name} must be nonnegative."
        raise ValueError(msg)


def _validate_positive_integer(name: str, value: object) -> None:
    """Require a positive integer."""
    _validate_nonnegative_integer(name, value)
    if value == 0:
        msg = f"{name} must be positive."
        raise ValueError(msg)


def _validate_float(name: str, value: object) -> None:
    """Require a built-in float."""
    if type(value) is not float:
        msg = f"{name} must be a float."
        raise TypeError(msg)


def _validate_positive_finite_float(name: str, value: object) -> None:
    """Require a positive finite float."""
    _validate_float(name, value)
    if not math.isfinite(value) or value <= 0:
        msg = f"{name} must be positive and finite."
        raise ValueError(msg)


def _validate_nonnegative_finite_float(name: str, value: object) -> None:
    """Require a nonnegative finite float."""
    _validate_float(name, value)
    if not math.isfinite(value) or value < 0:
        msg = f"{name} must be nonnegative and finite."
        raise ValueError(msg)


def _parse_integer(name: str, value: str) -> int:
    """Parse one integer field with a field-specific error."""
    try:
        return int(value)
    except ValueError as error:
        msg = f"{name} must encode an integer."
        raise ValueError(msg) from error


def _parse_float(name: str, value: str) -> float:
    """Parse one floating-point field with a field-specific error."""
    try:
        return float(value)
    except ValueError as error:
        msg = f"{name} must encode a float."
        raise ValueError(msg) from error


def _parse_optional_float(name: str, value: str) -> float | None:
    """Parse a float or interpret an empty CSV field as missing."""
    return _parse_float(name, value) if value else None


def _parse_boolean(name: str, value: str) -> bool:
    """Parse one Boolean field encoded by CSV."""
    if value == "True":
        return True
    if value == "False":
        return False
    msg = f"{name} must encode a Boolean."
    raise ValueError(msg)
