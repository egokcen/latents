"""Tensor parameters used within repeated GFA variational calculations."""

from typing import NamedTuple

import torch

from latents.data import GroupLayout
from latents.distributions import DiagonalGaussianPosterior, GammaPosterior
from latents.gfa.fitting.variational import GFAVariationalState
from latents.observation.gaussian import (
    BayesianGaussianObservationPosterior,
    GaussianLoadingPosterior,
)
from latents.state import StaticLatentPosterior


class GFAVariationalParameters(NamedTuple):
    """Store the tensors that parameterize one GFA variational iterate.

    Parameters
    ----------
    loading_mean : Tensor of float, shape (observation_dim, latent_dim)
        Mean of the loading-matrix posterior.
    loading_covariance_factor : Tensor of float
        Lower-triangular square-root factors of the row-wise loading
        covariances, with shape `(observation_dim, latent_dim, latent_dim)`.
    ard_shape : Tensor of float, shape (n_groups, latent_dim)
        Shape parameters of the automatic relevance determination (ARD)
        posteriors.
    ard_rate : Tensor of float, shape (n_groups, latent_dim)
        Rate parameters of the ARD posteriors.
    offset_mean : Tensor of float, shape (observation_dim,)
        Means of the observation-offset posteriors.
    offset_std : Tensor of float, shape (observation_dim,)
        Standard deviations of the observation-offset posteriors.
    noise_precision_shape : Tensor of float, shape (observation_dim,)
        Shape parameters of the observation-noise precision posteriors.
    noise_precision_rate : Tensor of float, shape (observation_dim,)
        Rate parameters of the observation-noise precision posteriors.
    latent_mean : Tensor of float, shape (n_samples, latent_dim)
        Means of the sample-specific latent posteriors.
    latent_covariance_cholesky : Tensor of float, shape (latent_dim, latent_dim)
        Shared lower-triangular Cholesky factor of the latent posterior
        covariance.

    Notes
    -----
    This internal representation keeps the evolving variational parameters in
    a flat, compiler-compatible container during repeated numerical
    calculations. Fixed model structure, including the group layout and
    loading mask, remains outside the container.

    The named tuple does not validate the tensors. Public posterior objects
    establish their documented shape and compatibility requirements before
    extraction and restore them during reconstruction.
    """

    loading_mean: torch.Tensor
    loading_covariance_factor: torch.Tensor
    ard_shape: torch.Tensor
    ard_rate: torch.Tensor
    offset_mean: torch.Tensor
    offset_std: torch.Tensor
    noise_precision_shape: torch.Tensor
    noise_precision_rate: torch.Tensor
    latent_mean: torch.Tensor
    latent_covariance_cholesky: torch.Tensor


def extract_variational_parameters(
    variational_state: GFAVariationalState,
) -> GFAVariationalParameters:
    """Extract numerical parameters from a typed variational state.

    Parameters
    ----------
    variational_state : GFAVariationalState
        Typed variational iterate at a public or solver boundary.

    Returns
    -------
    GFAVariationalParameters
        Tensor parameters of the same variational distributions.

    Notes
    -----
    Extraction does not clone or detach any tensor. The returned parameters
    retain the dtype, device, storage, and autograd connectivity of the typed
    state.
    """
    observation_posterior = variational_state.observation_posterior
    return GFAVariationalParameters(
        loading_mean=observation_posterior.loading.mean,
        loading_covariance_factor=observation_posterior.loading.covariance_factor,
        ard_shape=observation_posterior.ard.shape,
        ard_rate=observation_posterior.ard.rate,
        offset_mean=observation_posterior.offset.mean,
        offset_std=observation_posterior.offset.std,
        noise_precision_shape=observation_posterior.noise_precision.shape,
        noise_precision_rate=observation_posterior.noise_precision.rate,
        latent_mean=variational_state.latent_posterior.mean,
        latent_covariance_cholesky=(
            variational_state.latent_posterior.covariance_cholesky
        ),
    )


def reconstruct_variational_state(
    parameters: GFAVariationalParameters,
    *,
    group_layout: GroupLayout,
    loading_mask: torch.Tensor,
) -> GFAVariationalState:
    """Reconstruct a typed variational state from numerical parameters.

    Parameters
    ----------
    parameters : GFAVariationalParameters
        Tensors that parameterize the variational posterior distributions.
    group_layout : GroupLayout
        Contiguous observation-group layout for the loading posterior.
    loading_mask : Tensor of bool, shape (n_groups, latent_dim)
        Exact structural activity mask for loading blocks.

    Returns
    -------
    GFAVariationalState
        Typed variational state containing the supplied parameters.

    Notes
    -----
    Reconstruction applies the existing posterior constructors, including the
    exact structural loading mask. It does not detach the supplied tensors, so
    gradients remain connected across the numerical and typed
    representations.
    """
    observation_posterior = BayesianGaussianObservationPosterior(
        loading=GaussianLoadingPosterior(
            group_layout=group_layout,
            mean=parameters.loading_mean,
            covariance_factor=parameters.loading_covariance_factor,
            loading_mask=loading_mask,
        ),
        ard=GammaPosterior(
            shape=parameters.ard_shape,
            rate=parameters.ard_rate,
        ),
        offset=DiagonalGaussianPosterior(
            mean=parameters.offset_mean,
            std=parameters.offset_std,
        ),
        noise_precision=GammaPosterior(
            shape=parameters.noise_precision_shape,
            rate=parameters.noise_precision_rate,
        ),
    )
    latent_posterior = StaticLatentPosterior(
        mean=parameters.latent_mean,
        covariance_cholesky=parameters.latent_covariance_cholesky,
    )
    return GFAVariationalState(
        observation_posterior=observation_posterior,
        latent_posterior=latent_posterior,
    )
