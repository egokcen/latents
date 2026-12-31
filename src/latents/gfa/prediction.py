"""Prediction utilities for group factor analysis (GFA)."""

from dataclasses import dataclass
from itertools import pairwise

import torch

from latents.data import GroupLayout
from latents.gfa.functional import infer_latent_posterior
from latents.observation.gaussian import BayesianGaussianObservationPosterior


@dataclass(frozen=True, slots=True, eq=False)
class PredictionMetrics:
    """Store aggregate prediction metrics.

    Parameters
    ----------
    r2 : Tensor of float, scalar
        Coefficient of determination, commonly written R-squared.
    mean_squared_error : Tensor of float, scalar
        Mean squared prediction error across samples and observation dimensions.

    Raises
    ------
    TypeError
        If either field is not a floating-point tensor.
    ValueError
        If a field is not scalar, or the fields have different dtypes or devices.
    """

    r2: torch.Tensor
    mean_squared_error: torch.Tensor

    def __post_init__(self) -> None:
        for name, value in (
            ("r2", self.r2),
            ("mean_squared_error", self.mean_squared_error),
        ):
            if not isinstance(value, torch.Tensor):
                msg = f"{name} must be a torch.Tensor."
                raise TypeError(msg)
            if not torch.is_floating_point(value):
                msg = f"{name} must be a floating-point tensor."
                raise TypeError(msg)
            if value.ndim != 0:
                msg = f"{name} must be scalar."
                raise ValueError(msg)

        if self.mean_squared_error.dtype != self.r2.dtype:
            msg = "r2 and mean_squared_error must have identical dtypes."
            raise ValueError(msg)
        if self.mean_squared_error.device != self.r2.device:
            msg = "r2 and mean_squared_error must be on the same device."
            raise ValueError(msg)


def predict_group(
    source_group_observations: tuple[torch.Tensor, ...],
    observation_posterior: BayesianGaussianObservationPosterior,
    *,
    prediction_group_layout: GroupLayout,
    source_groups: tuple[int, ...],
    target_group: int,
) -> torch.Tensor:
    """Predict one observation group from selected source groups.

    Parameters
    ----------
    source_group_observations : tuple of Tensor
        Feature-last observations for the source groups. Entry `k` has shape
        `(n_samples, prediction_group_layout.dims[source_groups[k]])`.
    observation_posterior : BayesianGaussianObservationPosterior
        Fitted posterior over the complete Gaussian observation model.
    prediction_group_layout : GroupLayout
        Contiguous analysis groups spanning the complete fitted observation
        space. These groups may differ from the posterior's structural groups.
    source_groups : tuple of int
        Nonempty, strictly increasing indices identifying the supplied source
        groups in `prediction_group_layout`.
    target_group : int
        Index of the group to predict. The target must not also be a source.

    Returns
    -------
    Tensor of float, shape (n_samples, target_observation_dim)
        Posterior predictive mean for the target group.

    Raises
    ------
    TypeError
        If an input has an incompatible type.
    ValueError
        If the layouts, group indices, or source observation tensors are
        incompatible.

    Notes
    -----
    The function first infers the latent variables from the source observations.
    It then maps their posterior means into the target observation space using
    the target loading and offset posterior means. Observation noise does not
    contribute because it has zero mean.
    """
    if not isinstance(source_group_observations, tuple):
        msg = "source_group_observations must be a tuple of tensors."
        raise TypeError(msg)
    if not isinstance(observation_posterior, BayesianGaussianObservationPosterior):
        msg = (
            "observation_posterior must be a "
            "BayesianGaussianObservationPosterior object."
        )
        raise TypeError(msg)
    if not isinstance(prediction_group_layout, GroupLayout):
        msg = "prediction_group_layout must be a GroupLayout object."
        raise TypeError(msg)
    if not isinstance(source_groups, tuple):
        msg = "source_groups must be a tuple of integers."
        raise TypeError(msg)
    if type(target_group) is not int:
        msg = "target_group must be an integer."
        raise TypeError(msg)

    if prediction_group_layout.dim != observation_posterior.observation_dim:
        msg = "prediction_group_layout must span the fitted observation space."
        raise ValueError(msg)
    if not source_groups:
        msg = "source_groups must contain at least one group."
        raise ValueError(msg)
    if any(type(group) is not int for group in source_groups):
        msg = "source_groups must contain only integers."
        raise TypeError(msg)
    if any(
        current_group >= next_group
        for current_group, next_group in pairwise(source_groups)
    ):
        msg = "source_groups must be strictly increasing."
        raise ValueError(msg)
    if source_groups[0] < 0 or source_groups[-1] >= prediction_group_layout.n_groups:
        msg = "source_groups must lie within prediction_group_layout."
        raise ValueError(msg)
    if not 0 <= target_group < prediction_group_layout.n_groups:
        msg = "target_group must lie within prediction_group_layout."
        raise ValueError(msg)
    if target_group in source_groups:
        msg = "target_group must not also be a source group."
        raise ValueError(msg)
    if len(source_group_observations) != len(source_groups):
        msg = (
            "source_group_observations and source_groups must contain the same "
            "number of groups."
        )
        raise ValueError(msg)

    n_samples: int | None = None
    dtype: torch.dtype | None = None
    device: torch.device | None = None
    for observations, group in zip(
        source_group_observations,
        source_groups,
        strict=True,
    ):
        if not isinstance(observations, torch.Tensor):
            msg = "source_group_observations must contain only tensors."
            raise TypeError(msg)
        if not torch.is_floating_point(observations):
            msg = "source group observations must be floating-point tensors."
            raise TypeError(msg)
        if observations.ndim != 2:
            msg = (
                "Each source group observation tensor must have shape "
                "(n_samples, group_observation_dim)."
            )
            raise ValueError(msg)
        if observations.shape[0] == 0:
            msg = "Source group observations must contain at least one sample."
            raise ValueError(msg)
        if observations.shape[1] != prediction_group_layout.dims[group]:
            msg = "Each source observation dimension must match its group."
            raise ValueError(msg)

        if n_samples is None:
            n_samples = observations.shape[0]
            dtype = observations.dtype
            device = observations.device
        elif observations.shape[0] != n_samples:
            msg = "Source group observations must have the same n_samples."
            raise ValueError(msg)
        elif observations.dtype != dtype:
            msg = "Source group observations must have identical dtypes."
            raise ValueError(msg)
        elif observations.device != device:
            msg = "Source group observations must be on the same device."
            raise ValueError(msg)

    # Source tensors are concatenated in canonical group order. Their columns
    # therefore have the same order as the flattened full-model indices.
    source_observations = torch.cat(source_group_observations, dim=-1)
    source_indices = tuple(
        observation_index
        for group in source_groups
        for observation_index in range(
            prediction_group_layout.slices[group].start,
            prediction_group_layout.slices[group].stop,
        )
    )
    latent_posterior = infer_latent_posterior(
        source_observations,
        observation_posterior,
        observation_indices=source_indices,
    )

    target_slice = prediction_group_layout.slices[target_group]
    target_loading_mean = observation_posterior.loading.mean[target_slice]
    target_offset_mean = observation_posterior.offset.mean[target_slice]
    # (n_samples, latent_dim) x (latent_dim, target_observation_dim)
    # -> (n_samples, target_observation_dim)
    return latent_posterior.mean @ target_loading_mean.mT + target_offset_mean


def predict_leave_group_out(
    observations: torch.Tensor,
    observation_posterior: BayesianGaussianObservationPosterior,
    *,
    prediction_group_layout: GroupLayout,
) -> torch.Tensor:
    """Predict every observation group from all remaining groups.

    Parameters
    ----------
    observations : Tensor of float, shape (n_samples, observation_dim)
        Complete feature-last observations.
    observation_posterior : BayesianGaussianObservationPosterior
        Fitted posterior over the complete Gaussian observation model.
    prediction_group_layout : GroupLayout
        Contiguous groups used for leave-group-out prediction. The group layout must
        contain at least two groups and span the fitted observation space.

    Returns
    -------
    Tensor of float, shape (n_samples, observation_dim)
        Posterior predictive means in the original observation order. Each
        group is predicted without using its own observations.

    Raises
    ------
    TypeError
        If an input has an incompatible type.
    ValueError
        If the observations or prediction group layout are incompatible with the
        fitted posterior.
    """
    if not isinstance(observations, torch.Tensor):
        msg = "observations must be a torch.Tensor."
        raise TypeError(msg)
    if not torch.is_floating_point(observations):
        msg = "observations must be a floating-point tensor."
        raise TypeError(msg)
    if not isinstance(observation_posterior, BayesianGaussianObservationPosterior):
        msg = (
            "observation_posterior must be a "
            "BayesianGaussianObservationPosterior object."
        )
        raise TypeError(msg)
    if not isinstance(prediction_group_layout, GroupLayout):
        msg = "prediction_group_layout must be a GroupLayout object."
        raise TypeError(msg)

    if observations.ndim != 2:
        msg = "observations must have shape (n_samples, observation_dim)."
        raise ValueError(msg)
    if observations.shape[0] == 0:
        msg = "observations must contain at least one sample."
        raise ValueError(msg)
    if prediction_group_layout.n_groups < 2:
        msg = "prediction_group_layout must contain at least two groups."
        raise ValueError(msg)
    if prediction_group_layout.dim != observation_posterior.observation_dim:
        msg = "prediction_group_layout must span the fitted observation space."
        raise ValueError(msg)

    group_observations = prediction_group_layout.split(observations)
    group_predictions = []
    for target_group in range(prediction_group_layout.n_groups):
        source_groups = tuple(
            group
            for group in range(prediction_group_layout.n_groups)
            if group != target_group
        )
        source_group_observations = tuple(
            group_observations[group] for group in source_groups
        )
        group_predictions.append(
            predict_group(
                source_group_observations,
                observation_posterior,
                prediction_group_layout=prediction_group_layout,
                source_groups=source_groups,
                target_group=target_group,
            )
        )

    return torch.cat(group_predictions, dim=-1)


def prediction_metrics(
    observations: torch.Tensor,
    predictions: torch.Tensor,
) -> PredictionMetrics:
    """Calculate aggregate metrics for feature-last predictions.

    Parameters
    ----------
    observations : Tensor of float, shape (n_samples, observation_dim)
        Observed values containing at least two samples.
    predictions : Tensor of float, shape (n_samples, observation_dim)
        Predicted values corresponding elementwise to `observations`.

    Returns
    -------
    PredictionMetrics
        Scalar coefficient of determination and mean squared error.

    Raises
    ------
    TypeError
        If either input is not a floating-point tensor.
    ValueError
        If the inputs have incompatible shapes, dtypes, or devices, or contain
        fewer than two samples.

    Notes
    -----
    The coefficient of determination centers each observation dimension across
    samples, then pools squared errors and centered variation across all
    dimensions. It is undefined when the observations have no variation; in
    that case the calculation returns the resulting non-finite tensor value.
    """
    for name, value in (("observations", observations), ("predictions", predictions)):
        if not isinstance(value, torch.Tensor):
            msg = f"{name} must be a torch.Tensor."
            raise TypeError(msg)
        if not torch.is_floating_point(value):
            msg = f"{name} must be a floating-point tensor."
            raise TypeError(msg)
        if value.ndim != 2 or value.shape[1] == 0:
            msg = f"{name} must have shape (n_samples, observation_dim)."
            raise ValueError(msg)

    if observations.shape[0] < 2:
        msg = "observations and predictions must contain at least two samples."
        raise ValueError(msg)
    if predictions.shape != observations.shape:
        msg = "observations and predictions must have identical shapes."
        raise ValueError(msg)
    if predictions.dtype != observations.dtype:
        msg = "observations and predictions must have identical dtypes."
        raise ValueError(msg)
    if predictions.device != observations.device:
        msg = "observations and predictions must be on the same device."
        raise ValueError(msg)

    squared_error = (observations - predictions).square()
    mean_squared_error = squared_error.mean()

    # Any per-feature shift cancels when we subtract the mean. Using the first
    # sample lets us average small differences without rounding the mean back
    # to a large offset. Constant features become exactly zero.
    shifted = observations - observations[0]
    centered_observations = shifted - shifted.mean(dim=0, keepdim=True)
    r2 = 1.0 - squared_error.sum() / centered_observations.square().sum()
    return PredictionMetrics(r2=r2, mean_squared_error=mean_squared_error)


def leave_group_out_predictive_performance(
    observations: torch.Tensor,
    observation_posterior: BayesianGaussianObservationPosterior,
    *,
    prediction_group_layout: GroupLayout,
) -> PredictionMetrics:
    """Evaluate leave-group-out posterior predictive means.

    Parameters
    ----------
    observations : Tensor of float, shape (n_samples, observation_dim)
        Complete feature-last observations containing at least two samples.
    observation_posterior : BayesianGaussianObservationPosterior
        Fitted posterior over the complete Gaussian observation model.
    prediction_group_layout : GroupLayout
        Contiguous groups used for leave-group-out prediction.

    Returns
    -------
    PredictionMetrics
        Aggregate coefficient of determination and mean squared error.

    Raises
    ------
    TypeError
        If an input has an incompatible type.
    ValueError
        If the observations or prediction group layout are incompatible with the
        fitted posterior or contain fewer than two samples.
    """
    predictions = predict_leave_group_out(
        observations,
        observation_posterior,
        prediction_group_layout=prediction_group_layout,
    )
    return prediction_metrics(observations, predictions)
