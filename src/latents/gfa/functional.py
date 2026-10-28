"""Pure tensor updates for group factor analysis inference."""

import math
from dataclasses import replace
from itertools import pairwise

import torch

from latents.distributions import DiagonalGaussianPosterior, GammaPosterior
from latents.gfa.fitting.variational import GFAVariationalState
from latents.observation.gaussian import (
    BayesianGaussianObservationPosterior,
    GaussianLoadingPosterior,
)
from latents.observation.gaussian.priors import BayesianGaussianObservationPrior
from latents.state import StaticLatentPosterior


def infer_latent_posterior(
    observations: torch.Tensor,
    observation_posterior: BayesianGaussianObservationPosterior,
    *,
    observation_indices: tuple[int, ...] | None = None,
) -> StaticLatentPosterior:
    """Infer the static latent posterior for fixed observation parameters.

    The supplied observation columns may cover either the complete fitted
    observation space or a selected subset of its dimensions.

    Parameters
    ----------
    observations : Tensor of float, shape (n_samples, selected_observation_dim)
        Feature-last static observations.
    observation_posterior : BayesianGaussianObservationPosterior
        Posterior over the Gaussian observation parameters.
    observation_indices : tuple of int or None, default None
        Indices mapping the columns of `observations` to dimensions of the
        complete observation model. The indices must be nonempty and strictly
        increasing. If None, `observations` must contain every observation
        dimension in its original order.

    Returns
    -------
    StaticLatentPosterior
        Inferred posterior over the dataset-specific latent variables.

    Raises
    ------
    TypeError
        If an input or observation index has an incompatible type, or
        `observations` is not a floating-point tensor.
    ValueError
        If the observation shape, indices, dtype, or device is incompatible
        with the parameter posterior.

    Notes
    -----
    The inference assumes an independent standard-normal prior over each latent
    vector. It uses the expected noise precision for each observed dimension
    and the expected outer product of each loading row. Loading uncertainty
    therefore contributes to the latent posterior covariance.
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
    if observations.ndim != 2:
        msg = "observations must have shape (n_samples, observation_dim)."
        raise ValueError(msg)
    if observations.shape[0] == 0:
        msg = "observations must contain at least one sample."
        raise ValueError(msg)

    if observation_indices is not None:
        if not isinstance(observation_indices, tuple):
            msg = "observation_indices must be a tuple of integers or None."
            raise TypeError(msg)
        if any(type(index) is not int for index in observation_indices):
            msg = "observation_indices must contain only integers."
            raise TypeError(msg)
        if not observation_indices:
            msg = "observation_indices must contain at least one index."
            raise ValueError(msg)
        if any(
            current_index >= next_index
            for current_index, next_index in pairwise(observation_indices)
        ):
            msg = "observation_indices must be strictly increasing."
            raise ValueError(msg)
        if (
            observation_indices[0] < 0
            or observation_indices[-1] >= observation_posterior.observation_dim
        ):
            msg = "observation_indices must lie within the observation model."
            raise ValueError(msg)

    expected_observation_dim = (
        observation_posterior.observation_dim
        if observation_indices is None
        else len(observation_indices)
    )
    if observations.shape[1] != expected_observation_dim:
        msg = (
            "The observation dimension must match the dimensions selected by "
            "observation_indices."
        )
        raise ValueError(msg)

    loading_posterior = observation_posterior.loading
    if observations.dtype != loading_posterior.mean.dtype:
        msg = "observations and observation_posterior must have identical dtypes."
        raise ValueError(msg)
    if observations.device != loading_posterior.mean.device:
        msg = "observations and observation_posterior must be on the same device."
        raise ValueError(msg)

    loading_mean = loading_posterior.mean
    loading_second_moment = loading_posterior.second_moment
    offset_mean = observation_posterior.offset.mean
    noise_precision = observation_posterior.noise_precision.mean
    if observation_indices is not None:
        index = torch.tensor(
            observation_indices,
            dtype=torch.long,
            device=observations.device,
        )
        # Select matching rows from the complete fitted observation model.
        loading_mean = loading_mean.index_select(0, index)
        loading_second_moment = loading_second_moment.index_select(0, index)
        offset_mean = offset_mean.index_select(0, index)
        noise_precision = noise_precision.index_select(0, index)

    # Weight each loading-row second moment by its expected noise precision,
    # then sum over observation dimensions.
    # (observation_dim,) x (observation_dim, latent_dim, latent_dim)
    # -> (latent_dim, latent_dim)
    expected_data_precision = (
        noise_precision[:, None, None] * loading_second_moment
    ).sum(dim=0)
    posterior_precision = (
        torch.eye(
            observation_posterior.latent_dim,
            dtype=observations.dtype,
            device=observations.device,
        )
        + expected_data_precision
    )
    precision_cholesky = torch.linalg.cholesky(posterior_precision)

    centered_observations = observations - offset_mean
    # (n_samples, observation_dim) x (observation_dim, latent_dim)
    # -> (n_samples, latent_dim)
    natural_parameter = (centered_observations * noise_precision) @ loading_mean
    mean = torch.cholesky_solve(natural_parameter.mT, precision_cholesky).mT

    # StaticLatentPosterior stores a covariance Cholesky factor. Compute that
    # canonical representation from the precision factor without a generic
    # matrix inverse.
    covariance = torch.cholesky_inverse(precision_cholesky)
    covariance = 0.5 * (covariance + covariance.mT)
    covariance_cholesky = torch.linalg.cholesky(covariance)

    return StaticLatentPosterior(
        mean=mean,
        covariance_cholesky=covariance_cholesky,
    )


def update_loading_posterior(
    observations: torch.Tensor,
    observation_posterior: BayesianGaussianObservationPosterior,
    latent_posterior: StaticLatentPosterior,
) -> GaussianLoadingPosterior:
    """Update the loading posterior for fixed latent and scalar posteriors.

    This function performs the coordinate ascent variational inference update
    for the grouped loading matrix without mutating any input.

    Parameters
    ----------
    observations : Tensor of float, shape (n_samples, observation_dim)
        Feature-last static observations.
    observation_posterior : BayesianGaussianObservationPosterior
        Current posterior providing the loading structure, Automatic Relevance
        Determination parameters, offsets, and noise precisions.
    latent_posterior : StaticLatentPosterior
        Current posterior over the dataset-specific latent variables.

    Returns
    -------
    GaussianLoadingPosterior
        Updated posterior over the grouped loading matrix.

    Raises
    ------
    TypeError
        If an input has an incompatible type or `observations` is not a
        floating-point tensor.
    ValueError
        If input shapes, dtypes, or devices are incompatible.

    Notes
    -----
    Structurally inactive loading coordinates are excluded from each precision
    system. A finite identity block makes the fixed-size system positive
    definite, after which the returned posterior restores exact structural
    zeros.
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
    if not isinstance(latent_posterior, StaticLatentPosterior):
        msg = "latent_posterior must be a StaticLatentPosterior object."
        raise TypeError(msg)
    if observations.ndim != 2:
        msg = "observations must have shape (n_samples, observation_dim)."
        raise ValueError(msg)
    if observations.shape[0] == 0:
        msg = "observations must contain at least one sample."
        raise ValueError(msg)
    if observations.shape[1] != observation_posterior.observation_dim:
        msg = (
            "observations and observation_posterior must have the same observation_dim."
        )
        raise ValueError(msg)
    if observations.shape[0] != latent_posterior.n_samples:
        msg = "observations and latent_posterior must have the same n_samples."
        raise ValueError(msg)
    if observation_posterior.latent_dim != latent_posterior.latent_dim:
        msg = "observation and latent posteriors must have the same latent_dim."
        raise ValueError(msg)

    loading_posterior = observation_posterior.loading
    if observations.dtype != loading_posterior.mean.dtype:
        msg = "observations and observation_posterior must have identical dtypes."
        raise ValueError(msg)
    if observations.device != loading_posterior.mean.device:
        msg = "observations and observation_posterior must be on the same device."
        raise ValueError(msg)
    if latent_posterior.mean.dtype != observations.dtype:
        msg = "observations and latent_posterior must have identical dtypes."
        raise ValueError(msg)
    if latent_posterior.mean.device != observations.device:
        msg = "observations and latent_posterior must be on the same device."
        raise ValueError(msg)

    # Repeat each group-level ARD mean for the observation rows in that group.
    # (n_groups, latent_dim) -> (observation_dim, latent_dim)
    ard_mean = observation_posterior.ard.mean
    observation_ard_mean = torch.cat(
        tuple(
            ard_mean[group_index].expand(group_dim, -1)
            for group_index, group_dim in enumerate(
                observation_posterior.group_layout.dims
            )
        ),
        dim=0,
    )
    noise_precision = observation_posterior.noise_precision.mean

    # Each observation row has its own posterior precision. The latent second
    # moment is shared across those row-wise systems.
    # (observation_dim, latent_dim) -> (observation_dim, latent_dim, latent_dim)
    posterior_precision = torch.diag_embed(observation_ard_mean) + (
        noise_precision[:, None, None] * latent_posterior.summed_second_moment
    )

    observation_mask = loading_posterior.observation_loading_mask
    # Remove active-inactive couplings, then give inactive coordinates an
    # independent unit precision so every fixed-size system remains finite.
    # (observation_dim, latent_dim) -> (observation_dim, latent_dim, latent_dim)
    matrix_mask = observation_mask.unsqueeze(-1) & observation_mask.unsqueeze(-2)
    masked_precision = torch.where(
        matrix_mask,
        posterior_precision,
        torch.zeros_like(posterior_precision),
    ) + torch.diag_embed((~observation_mask).to(dtype=observations.dtype))
    precision_cholesky = torch.linalg.cholesky(masked_precision)

    centered_observations = observations - observation_posterior.offset.mean
    # (observation_dim, n_samples) x (n_samples, latent_dim)
    # -> (observation_dim, latent_dim)
    observation_latent_cross = centered_observations.mT @ latent_posterior.mean
    mean = noise_precision[:, None] * torch.cholesky_solve(
        observation_latent_cross.unsqueeze(-1),
        precision_cholesky,
    ).squeeze(-1)

    covariance = torch.cholesky_inverse(precision_cholesky)
    covariance = 0.5 * (covariance + covariance.mT)
    covariance_factor = torch.linalg.cholesky(covariance)

    # The working solution still contains the artificial inactive identity
    # block. GaussianLoadingPosterior applies the group mask to the mean and
    # both latent dimensions of each covariance factor, restoring exact
    # structural zeros and zero gradients.
    return GaussianLoadingPosterior(
        group_layout=observation_posterior.group_layout,
        mean=mean,
        covariance_factor=covariance_factor,
        loading_mask=loading_posterior.loading_mask,
    )


def update_ard_posterior(
    loading_posterior: GaussianLoadingPosterior,
    observation_prior: BayesianGaussianObservationPrior,
) -> GammaPosterior:
    """Update the automatic relevance determination posterior.

    Parameters
    ----------
    loading_posterior : GaussianLoadingPosterior
        Current posterior over the grouped loading matrix.
    observation_prior : BayesianGaussianObservationPrior
        Prior providing the automatic relevance determination (ARD) shape and
        rate parameters.

    Returns
    -------
    GammaPosterior
        Updated ARD posterior with shape `(n_groups, latent_dim)`.

    Raises
    ------
    TypeError
        If either input has an incompatible type.
    ValueError
        If input layouts, latent dimensions, dtypes, or devices are
        incompatible.

    Notes
    -----
    The loading posterior mask is the structural authority for this numerical
    update. The caller must verify once before fitting or resuming that the
    prior and posterior masks describe the same model topology. Avoiding a
    tensor-value comparison here prevents synchronization inside the repeated
    coordinate update.

    Structurally inactive entries are returned as finite unit-shape,
    unit-rate placeholders with zero gradients.
    """
    if not isinstance(loading_posterior, GaussianLoadingPosterior):
        msg = "loading_posterior must be a GaussianLoadingPosterior object."
        raise TypeError(msg)
    if not isinstance(observation_prior, BayesianGaussianObservationPrior):
        msg = "observation_prior must be a BayesianGaussianObservationPrior object."
        raise TypeError(msg)
    if loading_posterior.group_layout != observation_prior.group_layout:
        msg = "loading_posterior and observation_prior must have identical layouts."
        raise ValueError(msg)
    if loading_posterior.latent_dim != observation_prior.latent_dim:
        msg = "loading_posterior and observation_prior must have the same latent_dim."
        raise ValueError(msg)
    if loading_posterior.mean.dtype != observation_prior.ard_shape.dtype:
        msg = "loading_posterior and observation_prior must have identical dtypes."
        raise ValueError(msg)
    if loading_posterior.mean.device != observation_prior.ard_shape.device:
        msg = "loading_posterior and observation_prior must be on the same device."
        raise ValueError(msg)

    # E[c_dj^2] summed over loading rows within each group:
    # (observation_dim, latent_dim) -> (n_groups, latent_dim)
    group_loading_energy = loading_posterior.expected_column_squared_norm

    # Every active ARD variable governs one coefficient per observation row in
    # its group, contributing one half to the conjugate Gamma shape.
    shape = torch.stack(
        tuple(
            observation_prior.ard_shape[group_index] + 0.5 * group_dim
            for group_index, group_dim in enumerate(loading_posterior.group_layout.dims)
        )
    )
    rate = observation_prior.ard_rate + 0.5 * group_loading_energy

    active_mask = loading_posterior.loading_mask
    return GammaPosterior(
        shape=torch.where(active_mask, shape, torch.ones_like(shape)),
        rate=torch.where(active_mask, rate, torch.ones_like(rate)),
    )


def update_offset_posterior(
    observations: torch.Tensor,
    observation_posterior: BayesianGaussianObservationPosterior,
    latent_posterior: StaticLatentPosterior,
    observation_prior: BayesianGaussianObservationPrior,
) -> DiagonalGaussianPosterior:
    """Update the Gaussian observation-offset posterior.

    This function performs the coordinate ascent variational inference update
    for the independent observation offsets without mutating any input.

    Parameters
    ----------
    observations : Tensor of float, shape (n_samples, observation_dim)
        Feature-last static observations.
    observation_posterior : BayesianGaussianObservationPosterior
        Current posterior providing the loading and noise-precision moments.
    latent_posterior : StaticLatentPosterior
        Current posterior over the dataset-specific latent variables.
    observation_prior : BayesianGaussianObservationPrior
        Prior providing the observation-offset precisions.

    Returns
    -------
    DiagonalGaussianPosterior
        Updated posterior over the independent observation offsets.

    Raises
    ------
    TypeError
        If an input has an incompatible type or `observations` is not a
        floating-point tensor.
    ValueError
        If input shapes, group layouts, dtypes, or devices are incompatible.

    Notes
    -----
    The mean-field update uses the expected loading matrix, latent variables,
    and observation-noise precisions. Loading and latent posterior uncertainty
    contribute to other coordinate updates, but not to this conditional
    posterior.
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
    if not isinstance(latent_posterior, StaticLatentPosterior):
        msg = "latent_posterior must be a StaticLatentPosterior object."
        raise TypeError(msg)
    if not isinstance(observation_prior, BayesianGaussianObservationPrior):
        msg = "observation_prior must be a BayesianGaussianObservationPrior object."
        raise TypeError(msg)
    if observations.ndim != 2:
        msg = "observations must have shape (n_samples, observation_dim)."
        raise ValueError(msg)
    if observations.shape[0] == 0:
        msg = "observations must contain at least one sample."
        raise ValueError(msg)
    if observations.shape[1] != observation_posterior.observation_dim:
        msg = (
            "observations and observation_posterior must have the same observation_dim."
        )
        raise ValueError(msg)
    if observations.shape[0] != latent_posterior.n_samples:
        msg = "observations and latent_posterior must have the same n_samples."
        raise ValueError(msg)
    if observation_posterior.latent_dim != latent_posterior.latent_dim:
        msg = "observation and latent posteriors must have the same latent_dim."
        raise ValueError(msg)
    if observation_posterior.group_layout != observation_prior.group_layout:
        msg = "observation_posterior and observation_prior must have identical layouts."
        raise ValueError(msg)
    if observation_posterior.latent_dim != observation_prior.latent_dim:
        msg = (
            "observation_posterior and observation_prior must have the same latent_dim."
        )
        raise ValueError(msg)

    loading_mean = observation_posterior.loading.mean
    compatible_tensors = (
        ("observations", observations),
        ("latent_posterior", latent_posterior.mean),
        ("observation_prior", observation_prior.offset_precision),
    )
    for name, tensor in compatible_tensors:
        if tensor.dtype != loading_mean.dtype:
            msg = f"{name} and observation_posterior must have identical dtypes."
            raise ValueError(msg)
        if tensor.device != loading_mean.device:
            msg = f"{name} and observation_posterior must be on the same device."
            raise ValueError(msg)

    noise_precision = observation_posterior.noise_precision.mean
    posterior_variance = (
        observation_prior.offset_precision + observations.shape[0] * noise_precision
    ).reciprocal()

    # observations: (n_samples, observation_dim), loading mean:
    # (observation_dim, latent_dim), latent mean: (n_samples, latent_dim)
    # -> residual: (n_samples, observation_dim)
    residual = observations - latent_posterior.mean @ loading_mean.mT
    mean = posterior_variance * noise_precision * residual.sum(dim=0)

    return DiagonalGaussianPosterior(
        mean=mean,
        std=posterior_variance.sqrt(),
    )


def _expected_reconstruction_error(
    observations: torch.Tensor,
    observation_posterior: BayesianGaussianObservationPosterior,
    latent_posterior: StaticLatentPosterior,
) -> torch.Tensor:
    """Compute expected squared reconstruction error by observed dimension."""
    loading_posterior = observation_posterior.loading
    offset = observation_posterior.offset

    # latent mean: (n_samples, latent_dim), loading mean:
    # (observation_dim, latent_dim) -> (n_samples, observation_dim)
    mean_reconstruction = latent_posterior.mean @ loading_posterior.mean.mT
    mean_residual = observations - offset.mean - mean_reconstruction

    # Decompose Var(c_d^T x_n) into positive covariance contributions. This
    # avoids subtracting the squared mean projection from its second moment.
    latent_covariance = (
        latent_posterior.covariance_cholesky @ latent_posterior.covariance_cholesky.mT
    )
    latent_mean_outer_sum = latent_posterior.mean.mT @ latent_posterior.mean

    # Loading means: (observation_dim, latent_dim), latent covariance:
    # (latent_dim, latent_dim) -> (observation_dim,)
    loading_mean_variance = latent_posterior.n_samples * (
        (loading_posterior.mean @ latent_covariance) * loading_posterior.mean
    ).sum(dim=-1)

    # The covariance contribution is tr(L L^T A) = sum(L * (A L)), where L is
    # each loading covariance factor and A is the summed latent second moment.
    # This form avoids constructing loading covariance and second-moment tensors.
    # A: (latent_dim, latent_dim), L: (observation_dim, latent_dim, latent_dim)
    # -> (observation_dim,)
    summed_latent_second_moment = (
        latent_posterior.n_samples * latent_covariance + latent_mean_outer_sum
    )
    covariance_weighted_factor = (
        summed_latent_second_moment @ loading_posterior.covariance_factor
    )
    loading_covariance_variance = (
        loading_posterior.covariance_factor * covariance_weighted_factor
    ).sum(dim=(-2, -1))
    projection_variance = loading_mean_variance + loading_covariance_variance

    return (
        mean_residual.square().sum(dim=0)
        + latent_posterior.n_samples * offset.variance
        + projection_variance
    )


def update_noise_precision_posterior(
    observations: torch.Tensor,
    observation_posterior: BayesianGaussianObservationPosterior,
    latent_posterior: StaticLatentPosterior,
    observation_prior: BayesianGaussianObservationPrior,
) -> GammaPosterior:
    """Update the Gaussian observation-noise precision posterior.

    This function performs the coordinate ascent variational inference update
    for the independent observation-noise precisions without mutating any
    input.

    Parameters
    ----------
    observations : Tensor of float, shape (n_samples, observation_dim)
        Feature-last static observations.
    observation_posterior : BayesianGaussianObservationPosterior
        Current posterior providing loading and offset moments.
    latent_posterior : StaticLatentPosterior
        Current posterior over the dataset-specific latent variables.
    observation_prior : BayesianGaussianObservationPrior
        Prior providing the Gamma shape and rate parameters.

    Returns
    -------
    GammaPosterior
        Updated posterior over independent observation-noise precisions.

    Raises
    ------
    TypeError
        If an input has an incompatible type or `observations` is not a
        floating-point tensor.
    ValueError
        If input shapes, group layouts, dtypes, or devices are incompatible.

    Notes
    -----
    The posterior rate includes uncertainty in the observation offsets,
    loading rows, and latent variables. The update returns the exact conjugate
    result and does not apply a maximum expected precision or variance floor.
    Such numerical policy belongs to the solver or complete update cycle.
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
    if not isinstance(latent_posterior, StaticLatentPosterior):
        msg = "latent_posterior must be a StaticLatentPosterior object."
        raise TypeError(msg)
    if not isinstance(observation_prior, BayesianGaussianObservationPrior):
        msg = "observation_prior must be a BayesianGaussianObservationPrior object."
        raise TypeError(msg)
    if observations.ndim != 2:
        msg = "observations must have shape (n_samples, observation_dim)."
        raise ValueError(msg)
    if observations.shape[0] == 0:
        msg = "observations must contain at least one sample."
        raise ValueError(msg)
    if observations.shape[1] != observation_posterior.observation_dim:
        msg = (
            "observations and observation_posterior must have the same observation_dim."
        )
        raise ValueError(msg)
    if observations.shape[0] != latent_posterior.n_samples:
        msg = "observations and latent_posterior must have the same n_samples."
        raise ValueError(msg)
    if observation_posterior.latent_dim != latent_posterior.latent_dim:
        msg = "observation and latent posteriors must have the same latent_dim."
        raise ValueError(msg)
    if observation_posterior.group_layout != observation_prior.group_layout:
        msg = "observation_posterior and observation_prior must have identical layouts."
        raise ValueError(msg)
    if observation_posterior.latent_dim != observation_prior.latent_dim:
        msg = (
            "observation_posterior and observation_prior must have the same latent_dim."
        )
        raise ValueError(msg)

    loading_mean = observation_posterior.loading.mean
    compatible_tensors = (
        ("observations", observations),
        ("latent_posterior", latent_posterior.mean),
        ("observation_prior", observation_prior.noise_precision_shape),
    )
    for name, tensor in compatible_tensors:
        if tensor.dtype != loading_mean.dtype:
            msg = f"{name} and observation_posterior must have identical dtypes."
            raise ValueError(msg)
        if tensor.device != loading_mean.device:
            msg = f"{name} and observation_posterior must be on the same device."
            raise ValueError(msg)

    shape = observation_prior.noise_precision_shape + 0.5 * observations.shape[0]
    reconstruction_error = _expected_reconstruction_error(
        observations,
        observation_posterior,
        latent_posterior,
    )
    rate = observation_prior.noise_precision_rate + 0.5 * reconstruction_error
    return GammaPosterior(shape=shape, rate=rate)


def _apply_minimum_private_variance(
    noise_precision_posterior: GammaPosterior,
    minimum_private_variance: torch.Tensor,
) -> GammaPosterior:
    """Bound the reciprocal posterior mean noise precision from below.

    Parameters
    ----------
    noise_precision_posterior : GammaPosterior
        Posterior over independent observation-noise precisions, with shape
        `(observation_dim,)`.
    minimum_private_variance : Tensor of float, shape (observation_dim,)
        Lower bound for the reciprocal posterior mean precision of each
        observed dimension.

    Returns
    -------
    GammaPosterior
        Posterior with unchanged shape parameters and rates adjusted only
        where the bound is active.

    Raises
    ------
    TypeError
        If an input has an incompatible type.
    ValueError
        If the bound has an incompatible shape, dtype, or device.

    Notes
    -----
    The bounded quantity is `1 / E[precision]`, which equals `rate / shape`
    under the shape-rate parameterization. It is not the posterior expectation
    of the inverse precision.

    The caller is responsible for providing positive, finite bounds. Avoiding
    value-based validation keeps this helper free of accelerator
    synchronization inside a repeated update cycle.
    """
    if not isinstance(noise_precision_posterior, GammaPosterior):
        msg = "noise_precision_posterior must be a GammaPosterior object."
        raise TypeError(msg)
    if noise_precision_posterior.shape.ndim != 1:
        msg = "noise_precision_posterior must have shape (observation_dim,)."
        raise ValueError(msg)
    if not isinstance(minimum_private_variance, torch.Tensor):
        msg = "minimum_private_variance must be a torch.Tensor."
        raise TypeError(msg)
    if not torch.is_floating_point(minimum_private_variance):
        msg = "minimum_private_variance must be a floating-point tensor."
        raise TypeError(msg)
    if minimum_private_variance.shape != noise_precision_posterior.shape.shape:
        msg = (
            "minimum_private_variance and noise_precision_posterior "
            "must have identical shapes."
        )
        raise ValueError(msg)
    if minimum_private_variance.dtype != noise_precision_posterior.shape.dtype:
        msg = (
            "minimum_private_variance and noise_precision_posterior "
            "must have identical dtypes."
        )
        raise ValueError(msg)
    if minimum_private_variance.device != noise_precision_posterior.shape.device:
        msg = (
            "minimum_private_variance and noise_precision_posterior "
            "must be on the same device."
        )
        raise ValueError(msg)

    private_variance = noise_precision_posterior.rate / noise_precision_posterior.shape
    bounded_rate = torch.where(
        private_variance < minimum_private_variance,
        noise_precision_posterior.shape * minimum_private_variance,
        noise_precision_posterior.rate,
    )
    return GammaPosterior(
        shape=noise_precision_posterior.shape,
        rate=bounded_rate,
    )


def gfa_cavi_step(
    observations: torch.Tensor,
    variational_state: GFAVariationalState,
    observation_prior: BayesianGaussianObservationPrior,
    *,
    minimum_private_variance: torch.Tensor | None = None,
) -> GFAVariationalState:
    """Perform one group factor analysis variational update cycle.

    Parameters
    ----------
    observations : Tensor of float, shape (n_samples, observation_dim)
        Feature-last static observations.
    variational_state : GFAVariationalState
        Complete variational iterate at the start of the cycle.
    observation_prior : BayesianGaussianObservationPrior
        Prior hyperparameters for the Bayesian Gaussian observation model.
    minimum_private_variance : Tensor of float or None, optional
        Per-dimension lower bounds on reciprocal posterior mean noise
        precision, with shape `(observation_dim,)`. `None` leaves the exact
        conjugate noise update unconstrained.

    Returns
    -------
    GFAVariationalState
        Complete variational iterate after one coordinate cycle.

    Raises
    ------
    TypeError
        If `variational_state`, `observation_prior`, or another update input has an
        incompatible type.
    ValueError
        If input shapes, group layouts, latent dimensions, dtypes, or devices
        are incompatible.

    Notes
    -----
    The Coordinate Ascent Variational Inference (CAVI) order is observation
    offset, loading matrix, automatic relevance determination parameters,
    observation-noise precision, and latent variables. Each coordinate sees
    earlier updates from the same cycle and later coordinates from
    `variational_state`.

    The optional private-variance constraint is applied after the conjugate
    noise update and before the latent update. The function does not mutate
    `variational_state`; a solver can therefore treat the returned object as
    the atomic completed-cycle variational state for checkpointing.
    """
    if not isinstance(variational_state, GFAVariationalState):
        msg = "variational_state must be a GFAVariationalState object."
        raise TypeError(msg)
    if not isinstance(observation_prior, BayesianGaussianObservationPrior):
        msg = "observation_prior must be a BayesianGaussianObservationPrior object."
        raise TypeError(msg)

    observation_posterior = variational_state.observation_posterior
    latent_posterior = variational_state.latent_posterior

    offset_posterior = update_offset_posterior(
        observations,
        observation_posterior,
        latent_posterior,
        observation_prior,
    )
    # The loading update consumes the joint posterior, so expose the new offset
    # while retaining the remaining coordinates from the incoming variational state.
    observation_posterior = replace(
        observation_posterior,
        offset=offset_posterior,
    )

    loading_posterior = update_loading_posterior(
        observations,
        observation_posterior,
        latent_posterior,
    )
    ard_posterior = update_ard_posterior(
        loading_posterior,
        observation_prior,
    )
    # ARD consumes the loading posterior directly. Assemble both new coordinates
    # together only when the noise update needs the joint posterior.
    observation_posterior = replace(
        observation_posterior,
        loading=loading_posterior,
        ard=ard_posterior,
    )

    noise_precision_posterior = update_noise_precision_posterior(
        observations,
        observation_posterior,
        latent_posterior,
        observation_prior,
    )
    if minimum_private_variance is not None:
        noise_precision_posterior = _apply_minimum_private_variance(
            noise_precision_posterior,
            minimum_private_variance,
        )
    # The final latent update must see the bounded noise precision, when enabled.
    observation_posterior = replace(
        observation_posterior,
        noise_precision=noise_precision_posterior,
    )

    latent_posterior = infer_latent_posterior(
        observations,
        observation_posterior,
    )
    return GFAVariationalState(
        observation_posterior=observation_posterior,
        latent_posterior=latent_posterior,
    )


def _negative_gamma_kl(
    posterior: GammaPosterior,
    prior_shape: torch.Tensor,
    prior_rate: torch.Tensor,
) -> torch.Tensor:
    """Compute elementwise negative Gamma Kullback-Leibler divergences."""
    return (
        prior_shape * torch.log(prior_rate)
        - torch.lgamma(prior_shape)
        + torch.lgamma(posterior.shape)
        - posterior.shape * torch.log(posterior.rate)
        + (prior_shape - posterior.shape) * posterior.expected_log
        + posterior.shape
        - prior_rate * posterior.mean
    )


def gfa_elbo(
    observations: torch.Tensor,
    variational_state: GFAVariationalState,
    observation_prior: BayesianGaussianObservationPrior,
) -> torch.Tensor:
    """Compute the group factor analysis evidence lower bound.

    Parameters
    ----------
    observations : Tensor of float, shape (n_samples, observation_dim)
        Feature-last static observations.
    variational_state : GFAVariationalState
        Complete variational state at which to evaluate the bound.
    observation_prior : BayesianGaussianObservationPrior
        Prior hyperparameters for the Bayesian Gaussian observation model.

    Returns
    -------
    Tensor of float, shape ()
        Scalar evidence lower bound (ELBO).

    Raises
    ------
    TypeError
        If an input has an incompatible type or `observations` is not a
        floating-point tensor.
    ValueError
        If input shapes, group layouts, latent dimensions, dtypes, or devices
        are incompatible.

    Notes
    -----
    The bound is evaluated from the current posterior moments. In particular,
    the expected reconstruction error is recomputed rather than inferred from
    the noise-posterior rate, which may encode the latent posterior from
    immediately before the latest latent coordinate update.

    Structurally inactive loading and automatic relevance determination (ARD)
    coordinates are excluded. The variational state's loading mask is the
    structural authority. A solver must verify before fitting or resuming that
    the prior and variational-state masks describe the same model topology.
    """
    if not isinstance(observations, torch.Tensor):
        msg = "observations must be a torch.Tensor."
        raise TypeError(msg)
    if not torch.is_floating_point(observations):
        msg = "observations must be a floating-point tensor."
        raise TypeError(msg)
    if not isinstance(variational_state, GFAVariationalState):
        msg = "variational_state must be a GFAVariationalState object."
        raise TypeError(msg)
    if not isinstance(observation_prior, BayesianGaussianObservationPrior):
        msg = "observation_prior must be a BayesianGaussianObservationPrior object."
        raise TypeError(msg)
    if observations.ndim != 2:
        msg = "observations must have shape (n_samples, observation_dim)."
        raise ValueError(msg)
    if observations.shape[0] == 0:
        msg = "observations must contain at least one sample."
        raise ValueError(msg)
    if observations.shape != (
        variational_state.n_samples,
        variational_state.observation_dim,
    ):
        msg = "observations and variational_state must have the same dimensions."
        raise ValueError(msg)
    if variational_state.group_layout != observation_prior.group_layout:
        msg = "variational_state and observation_prior must have identical layouts."
        raise ValueError(msg)
    if variational_state.latent_dim != observation_prior.latent_dim:
        msg = "variational_state and observation_prior must have the same latent_dim."
        raise ValueError(msg)
    if observations.dtype != variational_state.dtype:
        msg = "observations and variational_state must have identical dtypes."
        raise ValueError(msg)
    if observation_prior.ard_shape.dtype != variational_state.dtype:
        msg = "variational_state and observation_prior must have identical dtypes."
        raise ValueError(msg)
    if observations.device != variational_state.device:
        msg = "observations and variational_state must be on the same device."
        raise ValueError(msg)
    if observation_prior.ard_shape.device != variational_state.device:
        msg = "variational_state and observation_prior must be on the same device."
        raise ValueError(msg)

    observation_posterior = variational_state.observation_posterior
    latent_posterior = variational_state.latent_posterior
    loading_posterior = observation_posterior.loading
    noise_precision = observation_posterior.noise_precision
    n_samples = variational_state.n_samples

    reconstruction_error = _expected_reconstruction_error(
        observations,
        observation_posterior,
        latent_posterior,
    )
    # Expected log p(Y | X, C, d, phi), summed over samples and dimensions.
    # reconstruction_error, E[phi]: (observation_dim,) -> scalar
    expected_log_likelihood = (
        -0.5 * n_samples * variational_state.observation_dim * math.log(2 * math.pi)
        + 0.5 * n_samples * noise_precision.expected_log.sum()
        - 0.5 * (noise_precision.mean * reconstruction_error).sum()
    )

    # Negative KL[q(X) || p(X)] for an independent standard-normal prior.
    # q(x_n) shares one covariance across samples. Its log determinant and
    # covariance trace therefore contribute once per sample.
    # covariance_cholesky: (latent_dim, latent_dim) -> scalar statistics
    latent_factor_diagonal = latent_posterior.covariance_cholesky.diagonal()
    latent_logdet_covariance = 2 * torch.log(latent_factor_diagonal).sum()
    latent_covariance_trace = latent_posterior.covariance_cholesky.square().sum()
    latent_prior_minus_posterior = 0.5 * (
        n_samples
        * (
            variational_state.latent_dim
            + latent_logdet_covariance
            - latent_covariance_trace
        )
        - latent_posterior.mean.square().sum()
    )

    # Repeat group-level ARD moments for the loading rows governed by each group.
    # (n_groups, latent_dim) -> (observation_dim, latent_dim)
    observation_ard_mean = torch.cat(
        tuple(
            observation_posterior.ard.mean[group_index].expand(group_dim, -1)
            for group_index, group_dim in enumerate(variational_state.group_layout.dims)
        ),
        dim=0,
    )
    observation_expected_log_ard = torch.cat(
        tuple(
            observation_posterior.ard.expected_log[group_index].expand(group_dim, -1)
            for group_index, group_dim in enumerate(variational_state.group_layout.dims)
        ),
        dim=0,
    )
    observation_mask = loading_posterior.observation_loading_mask
    loading_expected_square = loading_posterior.expected_square

    # The loading contribution is E_q[log p(C | alpha) - log q(C)], or the
    # negative conditional loading KL averaged over q(alpha). The random ARD
    # precision prevents representing this term as one fixed-distribution KL.
    # loading factor: (observation_dim, latent_dim, latent_dim), expected square:
    # (observation_dim, latent_dim) -> row-wise scalar statistics
    # The dense masked factor has zero inactive diagonals and is singular in the
    # full latent space. Replacing only those diagonals with one yields a neutral
    # log contribution while retaining fixed shapes and finite derivatives.
    loading_factor_diagonal = loading_posterior.covariance_factor.diagonal(
        dim1=-2,
        dim2=-1,
    )
    safe_loading_factor_diagonal = torch.where(
        observation_mask,
        loading_factor_diagonal,
        torch.ones_like(loading_factor_diagonal),
    )
    loading_logdet_covariance = 2 * torch.log(safe_loading_factor_diagonal).sum(dim=-1)
    loading_expected_log_precision = torch.where(
        observation_mask,
        observation_expected_log_ard,
        torch.zeros_like(observation_expected_log_ard),
    ).sum(dim=-1)
    loading_expected_quadratic = torch.where(
        observation_mask,
        observation_ard_mean * loading_expected_square,
        torch.zeros_like(loading_expected_square),
    ).sum(dim=-1)
    # Each row-wise statistic has shape (observation_dim,); summing produces the
    # scalar loading contribution to the ELBO.
    loading_prior_minus_posterior = (
        0.5
        * (
            observation_mask.sum(dim=-1)
            + loading_logdet_covariance
            + loading_expected_log_precision
            - loading_expected_quadratic
        ).sum()
    )

    # Negative KL terms for group-level ARD posteriors and per-dimension
    # observation-noise posteriors. Inactive ARD placeholders do not contribute.
    # ARD terms: (n_groups, latent_dim) -> scalar; noise terms:
    # (observation_dim,) -> scalar
    ard_prior_minus_posterior = torch.where(
        loading_posterior.loading_mask,
        _negative_gamma_kl(
            observation_posterior.ard,
            observation_prior.ard_shape,
            observation_prior.ard_rate,
        ),
        torch.zeros_like(observation_posterior.ard.shape),
    ).sum()
    noise_prior_minus_posterior = _negative_gamma_kl(
        noise_precision,
        observation_prior.noise_precision_shape,
        observation_prior.noise_precision_rate,
    ).sum()

    # Negative KL[q(d) || p(d)]. The zero-mean offset prior has independent
    # dimensions with precision beta.
    # offset statistics and beta: (observation_dim,) -> scalar
    offset_prior_minus_posterior = (
        0.5
        * (
            1
            + torch.log(observation_prior.offset_precision)
            + 2 * torch.log(observation_posterior.offset.std)
            - observation_prior.offset_precision
            * observation_posterior.offset.second_moment
        ).sum()
    )

    return (
        expected_log_likelihood
        + latent_prior_minus_posterior
        + loading_prior_minus_posterior
        + ard_prior_minus_posterior
        + noise_prior_minus_posterior
        + offset_prior_minus_posterior
    )
