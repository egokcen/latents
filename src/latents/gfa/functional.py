"""Pure tensor updates for group factor analysis inference."""

from itertools import pairwise

import torch

from latents.distributions import DiagonalGaussianPosterior, GammaPosterior
from latents.gfa.fitting._variational_objective import variational_elbo
from latents.gfa.fitting._variational_parameters import (
    extract_variational_parameters,
    reconstruct_variational_state,
)
from latents.gfa.fitting._variational_updates import (
    cavi_parameter_step,
    infer_latent_parameters,
    update_ard_parameters,
    update_loading_parameters,
    update_noise_precision_parameters,
    update_offset_parameters,
)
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
    loading_covariance_factor = loading_posterior.covariance_factor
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
        loading_covariance_factor = loading_covariance_factor.index_select(0, index)
        offset_mean = offset_mean.index_select(0, index)
        noise_precision = noise_precision.index_select(0, index)

    mean, covariance_cholesky = infer_latent_parameters(
        observations,
        loading_mean,
        loading_covariance_factor,
        offset_mean,
        noise_precision,
    )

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

    mean, covariance_factor = update_loading_parameters(
        observations,
        latent_posterior.mean,
        latent_posterior.covariance_cholesky,
        observation_posterior.ard.mean,
        observation_posterior.offset.mean,
        observation_posterior.noise_precision.mean,
        observation_posterior.group_layout.dims,
        loading_posterior.loading_mask,
    )

    # Reapplying the group mask at the typed boundary preserves the public
    # posterior's structural authority and zero-gradient guarantee.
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

    shape, rate = update_ard_parameters(
        loading_posterior.mean,
        loading_posterior.covariance_factor,
        observation_prior.ard_shape,
        observation_prior.ard_rate,
        loading_posterior.group_layout.dims,
        loading_posterior.loading_mask,
    )
    return GammaPosterior(
        shape=shape,
        rate=rate,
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

    mean, std = update_offset_parameters(
        observations,
        loading_mean,
        latent_posterior.mean,
        observation_posterior.noise_precision.mean,
        observation_prior.offset_precision,
    )

    return DiagonalGaussianPosterior(
        mean=mean,
        std=std,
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

    shape, rate = update_noise_precision_parameters(
        observations,
        observation_posterior.loading.mean,
        observation_posterior.loading.covariance_factor,
        observation_posterior.offset.mean,
        observation_posterior.offset.std,
        latent_posterior.mean,
        latent_posterior.covariance_cholesky,
        observation_prior.noise_precision_shape,
        observation_prior.noise_precision_rate,
    )
    return GammaPosterior(shape=shape, rate=rate)


def _validate_gfa_variational_inputs(
    observations: torch.Tensor,
    variational_state: GFAVariationalState,
    observation_prior: BayesianGaussianObservationPrior,
) -> None:
    """Validate inputs shared by complete GFA variational calculations."""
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
    _validate_gfa_variational_inputs(
        observations,
        variational_state,
        observation_prior,
    )

    if minimum_private_variance is not None:
        if not isinstance(minimum_private_variance, torch.Tensor):
            msg = "minimum_private_variance must be a torch.Tensor or None."
            raise TypeError(msg)
        if not torch.is_floating_point(minimum_private_variance):
            msg = "minimum_private_variance must be a floating-point tensor."
            raise TypeError(msg)
        if minimum_private_variance.shape != (variational_state.observation_dim,):
            msg = "minimum_private_variance must have shape (observation_dim,)."
            raise ValueError(msg)
        if minimum_private_variance.dtype != variational_state.dtype:
            msg = (
                "minimum_private_variance and variational_state "
                "must have identical dtypes."
            )
            raise ValueError(msg)
        if minimum_private_variance.device != variational_state.device:
            msg = (
                "minimum_private_variance and variational_state "
                "must be on the same device."
            )
            raise ValueError(msg)

    loading_mask = variational_state.observation_posterior.loading.loading_mask
    updated_parameters = cavi_parameter_step(
        observations,
        extract_variational_parameters(variational_state),
        prior_ard_shape=observation_prior.ard_shape,
        prior_ard_rate=observation_prior.ard_rate,
        prior_offset_precision=observation_prior.offset_precision,
        prior_noise_precision_shape=observation_prior.noise_precision_shape,
        prior_noise_precision_rate=observation_prior.noise_precision_rate,
        group_dims=observation_prior.group_layout.dims,
        loading_mask=loading_mask,
        minimum_private_variance=minimum_private_variance,
    )
    return reconstruct_variational_state(
        updated_parameters,
        group_layout=variational_state.group_layout,
        loading_mask=loading_mask,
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
    _validate_gfa_variational_inputs(
        observations,
        variational_state,
        observation_prior,
    )
    return variational_elbo(
        observations,
        extract_variational_parameters(variational_state),
        prior_ard_shape=observation_prior.ard_shape,
        prior_ard_rate=observation_prior.ard_rate,
        prior_offset_precision=observation_prior.offset_precision,
        prior_noise_precision_shape=observation_prior.noise_precision_shape,
        prior_noise_precision_rate=observation_prior.noise_precision_rate,
        group_dims=variational_state.group_layout.dims,
        loading_mask=variational_state.observation_posterior.loading.loading_mask,
    )
