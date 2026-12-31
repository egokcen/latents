"""Dimensionality metrics for group factor analysis (GFA) benchmark fits."""

from dataclasses import dataclass

import torch

from benchmarks._common.metrics import (
    energy_outside_subspace_fraction,
    symmetric_subspace_error,
)
from benchmarks.gfa.dimensionality.design import DimensionalityDesign
from benchmarks.gfa.dimensionality.simulation import DimensionalityConditionSimulation
from benchmarks.gfa.fitting import GFAConditionFit
from latents.gfa.analysis import analyze_dimensionality


@dataclass(frozen=True, slots=True, eq=False)
class GFADimensionalityMetrics:
    """Store dimensionality metrics for one group factor analysis fit.

    Parameters
    ----------
    estimated_dimensionality : Tensor of int64, scalar
        Number of fitted latent dimensions selected by the configured analysis.
    estimated_signal_to_noise_ratio : Tensor of float, scalar
        Fitted group signal-to-noise ratio used by the dimensionality analysis.
    generating_energy_outside_fitted_fraction : Tensor of float, scalar
        Fraction of generating loading energy outside the selected fitted span.
    fitted_energy_outside_generating_fraction : Tensor of float, scalar
        Fraction of selected fitted loading energy outside the generating span.
        NaN if the selected fitted loadings have zero energy.
    loading_subspace_symmetric_error : Tensor of float, scalar
        Symmetric disagreement between the generating loading subspace and the
        subspace spanned by the selected fitted loading columns.

    Raises
    ------
    TypeError
        If a field has an incompatible tensor type or dtype.
    ValueError
        If fields are not scalars on a common device, or floating-point fields
        do not share a dtype.
    """

    estimated_dimensionality: torch.Tensor
    estimated_signal_to_noise_ratio: torch.Tensor
    generating_energy_outside_fitted_fraction: torch.Tensor
    fitted_energy_outside_generating_fraction: torch.Tensor
    loading_subspace_symmetric_error: torch.Tensor

    def __post_init__(self) -> None:
        if not isinstance(self.estimated_dimensionality, torch.Tensor):
            msg = "estimated_dimensionality must be a tensor."
            raise TypeError(msg)
        if self.estimated_dimensionality.dtype != torch.int64:
            msg = "estimated_dimensionality must have torch.int64 dtype."
            raise TypeError(msg)
        if self.estimated_dimensionality.ndim != 0:
            msg = "estimated_dimensionality must be a scalar."
            raise ValueError(msg)

        floating_fields = (
            (
                "estimated_signal_to_noise_ratio",
                self.estimated_signal_to_noise_ratio,
            ),
            (
                "generating_energy_outside_fitted_fraction",
                self.generating_energy_outside_fitted_fraction,
            ),
            (
                "fitted_energy_outside_generating_fraction",
                self.fitted_energy_outside_generating_fraction,
            ),
            (
                "loading_subspace_symmetric_error",
                self.loading_subspace_symmetric_error,
            ),
        )
        reference = self.estimated_signal_to_noise_ratio
        for name, value in floating_fields:
            if not isinstance(value, torch.Tensor) or not value.is_floating_point():
                msg = f"{name} must be a floating-point tensor."
                raise TypeError(msg)
            if value.ndim != 0:
                msg = f"{name} must be a scalar."
                raise ValueError(msg)
            if value.dtype != reference.dtype:
                msg = "All floating-point metrics must have identical dtypes."
                raise ValueError(msg)
            if value.device != reference.device:
                msg = "All metrics must be on the same device."
                raise ValueError(msg)
        if self.estimated_dimensionality.device != reference.device:
            msg = "All metrics must be on the same device."
            raise ValueError(msg)


def dimensionality_metrics(
    condition_fit: GFAConditionFit,
    *,
    design: DimensionalityDesign,
) -> GFADimensionalityMetrics:
    """Evaluate dimensionality and selected-subspace recovery for one GFA fit.

    Parameters
    ----------
    condition_fit : GFAConditionFit
        Fitted dimensionality-study condition and its generating quantities.
    design : DimensionalityDesign
        Study design supplying the dimensionality-analysis method and thresholds.

    Returns
    -------
    GFADimensionalityMetrics
        Discrete dimensionality and continuous subspace metrics on the fitted
        model's device.

    Raises
    ------
    TypeError
        If an argument has an incompatible type.
    ValueError
        If the fit does not belong to the dimensionality study, the study uses
        more than one observation group, or the condition is incompatible with
        the supplied design.

    Notes
    -----
    The benchmark deliberately studies one-group dimensionality. Multi-group
    structural recovery requires per-group or group-membership results rather
    than this study's single dimensionality estimate.

    If no fitted loading columns are selected, the symmetric error and the
    fraction of generating energy outside the fitted subspace are both one.
    The fraction of fitted energy outside the generating subspace is undefined.
    """
    simulation = _dimensionality_simulation_from_fit(condition_fit)
    if not isinstance(design, DimensionalityDesign):
        msg = "design must be a DimensionalityDesign."
        raise TypeError(msg)
    condition = simulation.condition
    if condition.group_dims != design.group_dims:
        msg = "condition group dimensions must match the dimensionality design."
        raise ValueError(msg)
    if condition.generating_latent_dim != design.generating_latent_dim:
        msg = "condition generating latent dimension must match the design."
        raise ValueError(msg)
    if condition.fitted_latent_dim != design.fitted_latent_dim:
        msg = "condition fitted latent dimension must match the design."
        raise ValueError(msg)
    if len(condition.group_dims) != 1:
        msg = "The dimensionality benchmark currently requires one group."
        raise ValueError(msg)

    analysis = analyze_dimensionality(
        condition_fit.model.observation_posterior,
        shared_variance_threshold=design.shared_variance_threshold,
        signal_to_noise_ratio_threshold=design.signal_to_noise_ratio_threshold,
        method=design.analysis_method,
    )
    selected_mask = analysis.significant_latent_mask[0]
    estimated_dimensionality = selected_mask.sum()

    generating_loading = simulation.generating_model.parameters.params.loading
    fitted_loading = condition_fit.model.observation_posterior.mean_parameters.loading
    selected_loading = fitted_loading[:, selected_mask]
    return GFADimensionalityMetrics(
        estimated_dimensionality=estimated_dimensionality,
        estimated_signal_to_noise_ratio=analysis.signal_to_noise_ratio[0],
        generating_energy_outside_fitted_fraction=energy_outside_subspace_fraction(
            generating_loading,
            selected_loading,
        ),
        fitted_energy_outside_generating_fraction=energy_outside_subspace_fraction(
            selected_loading,
            generating_loading,
        ),
        loading_subspace_symmetric_error=symmetric_subspace_error(
            generating_loading,
            selected_loading,
        ),
    )


def _dimensionality_simulation_from_fit(
    condition_fit: GFAConditionFit,
) -> DimensionalityConditionSimulation:
    """Return and type-narrow a dimensionality simulation from a fit."""
    if not isinstance(condition_fit, GFAConditionFit):
        msg = "condition_fit must be a GFAConditionFit."
        raise TypeError(msg)
    if not isinstance(condition_fit.simulation, DimensionalityConditionSimulation):
        msg = "condition_fit must belong to the dimensionality study."
        raise ValueError(msg)
    return condition_fit.simulation
