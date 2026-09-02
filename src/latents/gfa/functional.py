"""Pure tensor updates for Group Factor Analysis inference."""

import torch

from latents.observation.gaussian import BayesianGaussianObservationPosterior
from latents.state import StaticLatentPosterior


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
