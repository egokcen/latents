"""Pure tensor updates for Group Factor Analysis inference."""

from dataclasses import replace

import torch

from latents.distributions import DiagonalGaussianPosterior, GammaPosterior
from latents.observation.gaussian import (
    BayesianGaussianObservationPosterior,
    GaussianLoadingPosterior,
)
from latents.observation.gaussian.priors import BayesianGaussianObservationPrior
from latents.state import StaticLatentPosterior

from .variational import GFAVariationalState


def update_latent_posterior(
    observations: torch.Tensor,
    observation_posterior: BayesianGaussianObservationPosterior,
) -> StaticLatentPosterior:
    """Update the static latent posterior for fixed observation parameters.

    This function performs the coordinate ascent variational inference update
    for the latent variables without mutating either input.

    Parameters
    ----------
    observations : Tensor of float, shape (n_samples, observation_dim)
        Feature-last static observations.
    observation_posterior : BayesianGaussianObservationPosterior
        Current posterior over the Gaussian observation parameters.

    Returns
    -------
    StaticLatentPosterior
        Updated posterior over the dataset-specific latent variables.

    Raises
    ------
    TypeError
        If an input has an incompatible type or `observations` is not a
        floating-point tensor.
    ValueError
        If the observation shape, dtype, or device is incompatible with the
        parameter posterior.

    Notes
    -----
    The update assumes an independent standard-normal prior over each latent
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
    if observations.shape[1] != observation_posterior.observation_dim:
        msg = (
            "observations and observation_posterior must have the same observation_dim."
        )
        raise ValueError(msg)

    loading = observation_posterior.loading
    if observations.dtype != loading.mean.dtype:
        msg = "observations and observation_posterior must have identical dtypes."
        raise ValueError(msg)
    if observations.device != loading.mean.device:
        msg = "observations and observation_posterior must be on the same device."
        raise ValueError(msg)

    noise_precision = observation_posterior.noise_precision.mean

    # Weight each loading-row second moment by its expected noise precision,
    # then sum over observation dimensions.
    # (observation_dim,) x (observation_dim, latent_dim, latent_dim)
    # -> (latent_dim, latent_dim)
    expected_data_precision = (
        noise_precision[:, None, None] * loading.second_moment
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

    centered_observations = observations - observation_posterior.offset.mean
    # (n_samples, observation_dim) x (observation_dim, latent_dim)
    # -> (n_samples, latent_dim)
    natural_parameter = (centered_observations * noise_precision) @ loading.mean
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

    loading = observation_posterior.loading
    if observations.dtype != loading.mean.dtype:
        msg = "observations and observation_posterior must have identical dtypes."
        raise ValueError(msg)
    if observations.device != loading.mean.device:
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
            for group_index, group_dim in enumerate(observation_posterior.layout.dims)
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

    observation_mask = loading.observation_loading_mask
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
        layout=observation_posterior.layout,
        mean=mean,
        covariance_factor=covariance_factor,
        loading_mask=loading.loading_mask,
    )


def update_ard_posterior(
    loading_posterior: GaussianLoadingPosterior,
    observation_prior: BayesianGaussianObservationPrior,
) -> GammaPosterior:
    """Update the Automatic Relevance Determination posterior.

    Parameters
    ----------
    loading_posterior : GaussianLoadingPosterior
        Current posterior over the grouped loading matrix.
    observation_prior : BayesianGaussianObservationPrior
        Prior providing the Automatic Relevance Determination (ARD) shape and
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
    if loading_posterior.layout != observation_prior.layout:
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

    # The diagonal of each loading-row second moment is E[c_dj^2]. Sum those
    # values over observation rows within each group.
    # (observation_dim, latent_dim) -> (n_groups, latent_dim)
    loading_second_moment = loading_posterior.second_moment.diagonal(
        dim1=-2,
        dim2=-1,
    )
    group_loading_energy = torch.stack(
        tuple(
            loading_second_moment[group_slice].sum(dim=0)
            for group_slice in loading_posterior.layout.slices
        )
    )

    # Every active ARD variable governs one coefficient per observation row in
    # its group, contributing one half to the conjugate Gamma shape.
    shape = torch.stack(
        tuple(
            observation_prior.ard_shape[group_index] + 0.5 * group_dim
            for group_index, group_dim in enumerate(loading_posterior.layout.dims)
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
    if observation_posterior.layout != observation_prior.layout:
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
    loading = observation_posterior.loading
    offset = observation_posterior.offset

    # latent mean: (n_samples, latent_dim), loading mean:
    # (observation_dim, latent_dim) -> (n_samples, observation_dim)
    mean_reconstruction = latent_posterior.mean @ loading.mean.mT
    mean_residual = observations - offset.mean - mean_reconstruction

    # Decompose Var(c_d^T x_n) into positive covariance contributions. This
    # avoids subtracting the squared mean projection from its second moment.
    # loading second moments: (observation_dim, latent_dim, latent_dim),
    # shared latent covariance: (latent_dim, latent_dim) -> (observation_dim,)
    latent_covariance = (
        latent_posterior.covariance_cholesky @ latent_posterior.covariance_cholesky.mT
    )
    latent_mean_outer_sum = latent_posterior.mean.mT @ latent_posterior.mean
    projection_variance = latent_posterior.n_samples * torch.einsum(
        "dij,ij->d",
        loading.second_moment,
        latent_covariance,
    )
    # Loading covariance: (observation_dim, latent_dim, latent_dim), summed
    # latent mean outer products: (latent_dim, latent_dim) -> (observation_dim,)
    projection_variance = projection_variance + torch.einsum(
        "dij,ij->d",
        loading.covariance,
        latent_mean_outer_sum,
    )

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
    if observation_posterior.layout != observation_prior.layout:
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
    state: GFAVariationalState,
    observation_prior: BayesianGaussianObservationPrior,
    *,
    minimum_private_variance: torch.Tensor | None = None,
) -> GFAVariationalState:
    """Perform one Group Factor Analysis variational update cycle.

    Parameters
    ----------
    observations : Tensor of float, shape (n_samples, observation_dim)
        Feature-last static observations.
    state : GFAVariationalState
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
        If `state`, `observation_prior`, or another update input has an
        incompatible type.
    ValueError
        If input shapes, group layouts, latent dimensions, dtypes, or devices
        are incompatible.

    Notes
    -----
    The Coordinate Ascent Variational Inference (CAVI) order is observation
    offset, loading matrix, Automatic Relevance Determination parameters,
    observation-noise precision, and latent variables. Each coordinate sees
    earlier updates from the same cycle and later coordinates from `state`.

    The optional private-variance constraint is applied after the conjugate
    noise update and before the latent update. The function does not mutate
    `state`; a solver can therefore treat the returned object as the atomic
    completed-cycle state for checkpointing.
    """
    if not isinstance(state, GFAVariationalState):
        msg = "state must be a GFAVariationalState object."
        raise TypeError(msg)
    if not isinstance(observation_prior, BayesianGaussianObservationPrior):
        msg = "observation_prior must be a BayesianGaussianObservationPrior object."
        raise TypeError(msg)

    observation_posterior = state.observation_posterior
    latent_posterior = state.latent_posterior

    offset_posterior = update_offset_posterior(
        observations,
        observation_posterior,
        latent_posterior,
        observation_prior,
    )
    # The loading update consumes the joint posterior, so expose the new offset
    # while retaining the remaining coordinates from the incoming state.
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

    latent_posterior = update_latent_posterior(
        observations,
        observation_posterior,
    )
    return GFAVariationalState(
        observation_posterior=observation_posterior,
        latent_posterior=latent_posterior,
    )
