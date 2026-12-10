"""Recovery metrics for group factor analysis benchmark fits."""

from dataclasses import dataclass

import torch

from benchmarks._common.metrics import (
    match_latent_dimensions,
    relative_l2_error,
    subspace_omission_error,
    symmetric_subspace_error,
)
from benchmarks.gfa.fitting import GFAConditionFit
from benchmarks.gfa.recovery.simulation import RecoveryConditionSimulation
from latents.gfa.prediction import (
    PredictionMetrics,
    leave_group_out_predictive_performance,
    prediction_metrics,
)
from latents.observation.gaussian import conditional_mean


@dataclass(frozen=True, slots=True, eq=False)
class GFARecoveryMetrics:
    """Store recovery metrics for one group factor analysis fit.

    Parameters
    ----------
    loading_subspace_omission_error : Tensor of float, scalar
        Fraction of the generating loading subspace omitted by the fitted
        posterior-mean loading matrix.
    loading_subspace_symmetric_error : Tensor of float, scalar
        Symmetric disagreement between the generating and fitted loading
        subspaces.
    offset_relative_error : Tensor of float, scalar
        Relative error of the posterior-mean observation offsets.
    noise_variance_relative_error : Tensor of float, scalar
        Relative error of observation-noise variances inferred from precision
        parameters.
    ard_variance_relative_error : Tensor of float, scalar
        Relative error of automatic relevance determination (ARD) variances
        after matching fitted latent dimensions to generating dimensions.
    denoised_signal_r2 : Tensor of float, scalar
        Coefficient of determination, commonly written R-squared, between the
        generating and fitted noise-free observation signals.

    Raises
    ------
    TypeError
        If a field is not a floating-point tensor.
    ValueError
        If fields are not scalars with identical data types and devices.
    """

    loading_subspace_omission_error: torch.Tensor
    loading_subspace_symmetric_error: torch.Tensor
    offset_relative_error: torch.Tensor
    noise_variance_relative_error: torch.Tensor
    ard_variance_relative_error: torch.Tensor
    denoised_signal_r2: torch.Tensor

    def __post_init__(self) -> None:
        fields = (
            ("loading_subspace_omission_error", self.loading_subspace_omission_error),
            (
                "loading_subspace_symmetric_error",
                self.loading_subspace_symmetric_error,
            ),
            ("offset_relative_error", self.offset_relative_error),
            ("noise_variance_relative_error", self.noise_variance_relative_error),
            ("ard_variance_relative_error", self.ard_variance_relative_error),
            ("denoised_signal_r2", self.denoised_signal_r2),
        )
        reference = self.loading_subspace_omission_error
        for name, value in fields:
            if not isinstance(value, torch.Tensor) or not value.is_floating_point():
                msg = f"{name} must be a floating-point tensor."
                raise TypeError(msg)
            if value.ndim != 0:
                msg = f"{name} must be a scalar."
                raise ValueError(msg)
            if value.dtype != reference.dtype:
                msg = "All metrics must have identical dtypes."
                raise ValueError(msg)
            if value.device != reference.device:
                msg = "All metrics must be on the same device."
                raise ValueError(msg)


@dataclass(frozen=True, slots=True, eq=False)
class GFARecoveryLimits:
    """Store population limits implied by one GFA generating model.

    Parameters
    ----------
    denoised_signal_r2 : Tensor of float, scalar
        Best population R-squared for reconstructing the noise-free observation
        signal from all noisy observations.
    prediction_r2 : Tensor of float, scalar, or None
        Best population leave-group-out R-squared. A one-group condition stores
        `None` because it has no source group from which to predict.

    Raises
    ------
    TypeError
        If a limit is not a floating-point tensor or `None` where supported.
    ValueError
        If tensors are not scalars with identical data types and devices.
    """

    denoised_signal_r2: torch.Tensor
    prediction_r2: torch.Tensor | None

    def __post_init__(self) -> None:
        if (
            not isinstance(self.denoised_signal_r2, torch.Tensor)
            or not self.denoised_signal_r2.is_floating_point()
        ):
            msg = "denoised_signal_r2 must be a floating-point tensor."
            raise TypeError(msg)
        if self.denoised_signal_r2.ndim != 0:
            msg = "denoised_signal_r2 must be a scalar."
            raise ValueError(msg)
        if self.prediction_r2 is None:
            return
        if (
            not isinstance(self.prediction_r2, torch.Tensor)
            or not self.prediction_r2.is_floating_point()
        ):
            msg = "prediction_r2 must be a floating-point tensor or None."
            raise TypeError(msg)
        if self.prediction_r2.ndim != 0:
            msg = "prediction_r2 must be a scalar."
            raise ValueError(msg)
        if self.prediction_r2.dtype != self.denoised_signal_r2.dtype:
            msg = "Recovery limits must have identical dtypes."
            raise ValueError(msg)
        if self.prediction_r2.device != self.denoised_signal_r2.device:
            msg = "Recovery limits must be on the same device."
            raise ValueError(msg)


def recovery_metrics(condition_fit: GFAConditionFit) -> GFARecoveryMetrics:
    """Evaluate parameter and denoised-signal recovery for one GFA fit.

    Parameters
    ----------
    condition_fit : GFAConditionFit
        Fitted recovery-study condition and its generating quantities.

    Returns
    -------
    GFARecoveryMetrics
        Scalar recovery metrics on the fitted model's data type and device.

    Raises
    ------
    TypeError
        If `condition_fit` has an incompatible type.
    ValueError
        If the fit belongs to the dimensionality study rather than the recovery
        study.

    Notes
    -----
    Noise and ARD variances are represented as the reciprocals of generating
    precisions and posterior mean precisions. The ARD comparison uses training
    latent variables only to resolve the fitted dimensions' ordering and sign
    ambiguity.
    """
    simulation = _recovery_simulation_from_fit(condition_fit)

    generating_parameters = simulation.generating_model.parameters
    generating_params = generating_parameters.params
    observation_posterior = condition_fit.model.observation_posterior
    fitted_params = observation_posterior.mean_parameters
    fitted_latents = condition_fit.result.training_posterior.mean

    latent_permutation = match_latent_dimensions(
        simulation.training.latent_variables,
        fitted_latents,
    )
    generating_ard_variance = generating_parameters.ard.reciprocal()
    fitted_ard_variance = observation_posterior.ard.mean.reciprocal().index_select(
        -1,
        latent_permutation,
    )

    generating_signal = conditional_mean(
        simulation.training.latent_variables,
        generating_params,
    )
    fitted_signal = conditional_mean(fitted_latents, fitted_params)

    return GFARecoveryMetrics(
        loading_subspace_omission_error=subspace_omission_error(
            generating_params.loading,
            fitted_params.loading,
        ),
        loading_subspace_symmetric_error=symmetric_subspace_error(
            generating_params.loading,
            fitted_params.loading,
        ),
        offset_relative_error=relative_l2_error(
            generating_params.offset,
            fitted_params.offset,
        ),
        noise_variance_relative_error=relative_l2_error(
            generating_params.noise_precision.reciprocal(),
            fitted_params.noise_precision.reciprocal(),
        ),
        ard_variance_relative_error=relative_l2_error(
            generating_ard_variance,
            fitted_ard_variance,
        ),
        denoised_signal_r2=prediction_metrics(
            generating_signal,
            fitted_signal,
        ).r2,
    )


def recovery_limits(simulation: RecoveryConditionSimulation) -> GFARecoveryLimits:
    r"""Calculate population recovery limits from a GFA generating model.

    Parameters
    ----------
    simulation : RecoveryConditionSimulation
        Recovery condition containing the known generating parameters.

    Returns
    -------
    GFARecoveryLimits
        Best denoised-signal and leave-group-out prediction R-squared values
        available from posterior means under the generating model.

    Raises
    ------
    TypeError
        If `simulation` has an incompatible type.

    Notes
    -----
    For source observations with loading matrix :math:`C_S` and diagonal noise
    precision :math:`\Psi_S^{-1}`, the conditional latent covariance is

    .. math::

        \Sigma_{x \mid y_S}
        = \left(I + C_S^\top \Psi_S^{-1} C_S\right)^{-1}.

    The limits use the generating parameters directly. They therefore isolate
    uncertainty that remains even after parameter-estimation error has vanished.
    """
    if not isinstance(simulation, RecoveryConditionSimulation):
        msg = "simulation must be a RecoveryConditionSimulation."
        raise TypeError(msg)

    parameters = simulation.generating_model.parameters
    loading = parameters.params.loading
    noise_precision = parameters.params.noise_precision
    latent_covariance = _conditional_latent_covariance(loading, noise_precision)

    # C @ covariance has shape (observation_dim, latent_dim). The elementwise
    # product computes tr(C covariance C^T) without forming a square matrix in
    # observation space.
    signal_residual_variance = (loading @ latent_covariance * loading).sum()
    signal_variance = loading.square().sum()
    denoised_signal_r2 = 1.0 - signal_residual_variance / signal_variance

    if parameters.group_layout.n_groups == 1:
        return GFARecoveryLimits(
            denoised_signal_r2=denoised_signal_r2,
            prediction_r2=None,
        )

    loading_by_group = torch.split(
        loading,
        parameters.group_layout.dims,
        dim=-2,
    )
    noise_precision_by_group = torch.split(
        noise_precision,
        parameters.group_layout.dims,
        dim=-1,
    )
    prediction_residual_variance = torch.zeros_like(signal_variance)
    for target_group in range(parameters.group_layout.n_groups):
        source_loading = torch.cat(
            tuple(
                group_loading
                for group, group_loading in enumerate(loading_by_group)
                if group != target_group
            ),
            dim=0,
        )
        source_noise_precision = torch.cat(
            tuple(
                group_precision
                for group, group_precision in enumerate(noise_precision_by_group)
                if group != target_group
            ),
            dim=0,
        )
        source_latent_covariance = _conditional_latent_covariance(
            source_loading,
            source_noise_precision,
        )
        target_loading = loading_by_group[target_group]
        target_noise_variance = noise_precision_by_group[target_group].reciprocal()
        prediction_residual_variance = prediction_residual_variance + (
            (target_loading @ source_latent_covariance * target_loading).sum()
            + target_noise_variance.sum()
        )

    observation_variance = signal_variance + noise_precision.reciprocal().sum()
    prediction_r2 = 1.0 - prediction_residual_variance / observation_variance
    return GFARecoveryLimits(
        denoised_signal_r2=denoised_signal_r2,
        prediction_r2=prediction_r2,
    )


def held_out_prediction_metrics(
    condition_fit: GFAConditionFit,
) -> PredictionMetrics | None:
    """Evaluate held-out leave-group-out prediction for one recovery fit.

    Parameters
    ----------
    condition_fit : GFAConditionFit
        Fitted recovery-study condition and its held-out observations.

    Returns
    -------
    PredictionMetrics or None
        Pooled coefficient of determination and mean squared error across held-out
        groups. A one-group condition returns `None` because it has no remaining
        source group from which to make a prediction.

    Raises
    ------
    TypeError
        If `condition_fit` has an incompatible type.
    ValueError
        If the fit belongs to the dimensionality study rather than the recovery
        study.
    """
    simulation = _recovery_simulation_from_fit(condition_fit)
    if condition_fit.model.group_layout.n_groups == 1:
        return None

    return leave_group_out_predictive_performance(
        simulation.held_out.observations,
        condition_fit.model.observation_posterior,
        prediction_group_layout=condition_fit.model.group_layout,
    )


def _conditional_latent_covariance(
    loading: torch.Tensor,
    noise_precision: torch.Tensor,
) -> torch.Tensor:
    """Calculate latent covariance conditional on selected observations."""
    latent_dim = loading.shape[-1]
    identity = torch.eye(latent_dim, dtype=loading.dtype, device=loading.device)
    # noise_precision[:, None] scales every loading row before C^T Psi^-1 C.
    conditional_precision = identity + loading.mT @ (noise_precision[:, None] * loading)
    precision_cholesky = torch.linalg.cholesky(conditional_precision)
    return torch.cholesky_solve(identity, precision_cholesky)


def _recovery_simulation_from_fit(
    condition_fit: GFAConditionFit,
) -> RecoveryConditionSimulation:
    """Return a fit's recovery simulation after validating its study."""
    if not isinstance(condition_fit, GFAConditionFit):
        msg = "condition_fit must be a GFAConditionFit."
        raise TypeError(msg)
    if not isinstance(condition_fit.simulation, RecoveryConditionSimulation):
        msg = "condition_fit must belong to the recovery study."
        raise ValueError(msg)
    return condition_fit.simulation
