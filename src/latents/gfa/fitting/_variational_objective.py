"""Tensor calculation of the GFA variational objective."""

import math

import torch

from latents.gfa.fitting._variational_parameters import GFAVariationalParameters
from latents.gfa.fitting._variational_updates import expected_reconstruction_error


def _negative_gamma_kl(
    shape: torch.Tensor,
    rate: torch.Tensor,
    prior_shape: torch.Tensor,
    prior_rate: torch.Tensor,
) -> torch.Tensor:
    """Compute elementwise negative Gamma Kullback-Leibler divergences."""
    mean = shape / rate
    expected_log = torch.digamma(shape) - torch.log(rate)
    return (
        prior_shape * torch.log(prior_rate)
        - torch.lgamma(prior_shape)
        + torch.lgamma(shape)
        - shape * torch.log(rate)
        + (prior_shape - shape) * expected_log
        + shape
        - prior_rate * mean
    )


def variational_elbo(
    observations: torch.Tensor,
    parameters: GFAVariationalParameters,
    *,
    prior_ard_shape: torch.Tensor,
    prior_ard_rate: torch.Tensor,
    prior_offset_precision: torch.Tensor,
    prior_noise_precision_shape: torch.Tensor,
    prior_noise_precision_rate: torch.Tensor,
    group_dims: tuple[int, ...],
    loading_mask: torch.Tensor | None,
) -> torch.Tensor:
    """Compute the group factor analysis evidence lower bound from tensors.

    Parameters
    ----------
    observations : Tensor of float, shape (n_samples, observation_dim)
        Feature-last static observations.
    parameters : GFAVariationalParameters
        Parameters of the variational posterior distributions.
    prior_ard_shape : Tensor of float, shape (n_groups, latent_dim)
        Prior automatic relevance determination (ARD) shape parameters.
    prior_ard_rate : Tensor of float, shape (n_groups, latent_dim)
        Prior ARD rate parameters.
    prior_offset_precision : Tensor of float, shape (observation_dim,)
        Prior precision for each observation offset.
    prior_noise_precision_shape : Tensor of float, shape (observation_dim,)
        Prior observation-noise precision shape parameters.
    prior_noise_precision_rate : Tensor of float, shape (observation_dim,)
        Prior observation-noise precision rate parameters.
    group_dims : tuple of int
        Number of contiguous observation dimensions in each group.
    loading_mask : Tensor of bool, shape (n_groups, latent_dim), or None
        Exact structural activity mask for loading blocks. `None` indicates
        that every loading block is active and skips masking operations.

    Returns
    -------
    Tensor of float, shape ()
        Scalar evidence lower bound (ELBO).

    Notes
    -----
    The expected reconstruction error is recomputed from the current
    parameters. It is not inferred from the noise-posterior rate, which may
    encode the latent posterior from immediately before the latest latent
    coordinate update.

    This internal function assumes that a public function or solver has already
    established compatible shapes, dtypes, devices, group dimensions, and
    structural masks. It does not mutate, clone, or detach its inputs.
    """
    n_samples, observation_dim = observations.shape
    latent_dim = parameters.loading_mean.shape[1]
    noise_precision_mean = (
        parameters.noise_precision_shape / parameters.noise_precision_rate
    )
    noise_precision_expected_log = torch.digamma(
        parameters.noise_precision_shape
    ) - torch.log(parameters.noise_precision_rate)

    # Expected log p(Y | X, C, d, phi). The expected reconstruction error
    # includes uncertainty in the offsets, loadings, and latent variables.
    reconstruction_error = expected_reconstruction_error(
        observations,
        parameters.loading_mean,
        parameters.loading_covariance_factor,
        parameters.offset_mean,
        parameters.offset_std,
        parameters.latent_mean,
        parameters.latent_covariance_cholesky,
    )
    # reconstruction_error, E[phi]: (observation_dim,) -> scalar
    expected_log_likelihood = (
        -0.5 * n_samples * observation_dim * math.log(2 * math.pi)
        + 0.5 * n_samples * noise_precision_expected_log.sum()
        - 0.5 * (noise_precision_mean * reconstruction_error).sum()
    )

    # Negative KL[q(X) || p(X)] for an independent standard-normal prior. The
    # latent posterior shares one covariance across samples, so its log
    # determinant and trace each contribute once per sample.
    # covariance factor: (latent_dim, latent_dim) -> scalar statistics
    latent_factor_diagonal = parameters.latent_covariance_cholesky.diagonal()
    latent_logdet_covariance = 2 * torch.log(latent_factor_diagonal).sum()
    latent_covariance_trace = parameters.latent_covariance_cholesky.square().sum()
    latent_prior_minus_posterior = 0.5 * (
        n_samples * (latent_dim + latent_logdet_covariance - latent_covariance_trace)
        - parameters.latent_mean.square().sum()
    )

    ard_mean = parameters.ard_shape / parameters.ard_rate
    ard_expected_log = torch.digamma(parameters.ard_shape) - torch.log(
        parameters.ard_rate
    )
    # Repeat group-level ARD moments for the loading rows governed by each
    # group: (n_groups, latent_dim) -> (observation_dim, latent_dim).
    observation_ard_mean = torch.cat(
        tuple(
            ard_mean[group_index].expand(group_dim, -1)
            for group_index, group_dim in enumerate(group_dims)
        ),
        dim=0,
    )
    observation_expected_log_ard = torch.cat(
        tuple(
            ard_expected_log[group_index].expand(group_dim, -1)
            for group_index, group_dim in enumerate(group_dims)
        ),
        dim=0,
    )
    # E[c_dj^2] for every loading coefficient:
    # loading mean: (observation_dim, latent_dim), loading covariance factor:
    # (observation_dim, latent_dim, latent_dim)
    # -> loading_expected_square: (observation_dim, latent_dim)
    loading_expected_square = (
        parameters.loading_mean.square()
        + torch.linalg.vector_norm(
            parameters.loading_covariance_factor,
            dim=-1,
        ).square()
    )
    loading_factor_diagonal = parameters.loading_covariance_factor.diagonal(
        dim1=-2,
        dim2=-1,
    )

    if loading_mask is None:
        # The all-active solver path avoids constructing and applying an
        # observation-level mask on every objective evaluation.
        loading_logdet_covariance = 2 * torch.log(loading_factor_diagonal).sum(dim=-1)
        loading_expected_log_precision = observation_expected_log_ard.sum(dim=-1)
        loading_expected_quadratic = (
            observation_ard_mean * loading_expected_square
        ).sum(dim=-1)
        active_loading_dim = latent_dim
        ard_prior_minus_posterior = _negative_gamma_kl(
            parameters.ard_shape,
            parameters.ard_rate,
            prior_ard_shape,
            prior_ard_rate,
        ).sum()
    else:
        # Expand the group mask to loading rows:
        # (n_groups, latent_dim) -> (observation_dim, latent_dim).
        observation_mask = torch.cat(
            tuple(
                loading_mask[group_index].expand(group_dim, -1)
                for group_index, group_dim in enumerate(group_dims)
            ),
            dim=0,
        )
        # Inactive factor diagonals are zero. Replacing them with one gives a
        # neutral log contribution while retaining fixed tensor shapes.
        safe_loading_factor_diagonal = torch.where(
            observation_mask,
            loading_factor_diagonal,
            torch.ones_like(loading_factor_diagonal),
        )
        loading_logdet_covariance = 2 * torch.log(safe_loading_factor_diagonal).sum(
            dim=-1
        )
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
        active_loading_dim = observation_mask.sum(dim=-1)
        ard_prior_minus_posterior = torch.where(
            loading_mask,
            _negative_gamma_kl(
                parameters.ard_shape,
                parameters.ard_rate,
                prior_ard_shape,
                prior_ard_rate,
            ),
            torch.zeros_like(parameters.ard_shape),
        ).sum()

    # The loading contribution is E_q[log p(C | alpha) - log q(C)]. The random
    # ARD precision means that this is not a KL divergence against one fixed
    # Gaussian prior. Each intermediate statistic has shape (observation_dim,)
    # before the final sum over loading rows.
    loading_prior_minus_posterior = (
        0.5
        * (
            active_loading_dim
            + loading_logdet_covariance
            + loading_expected_log_precision
            - loading_expected_quadratic
        ).sum()
    )

    # Negative KL terms for the group-level ARD posteriors were computed with
    # the loading contribution above. Noise terms have shape (observation_dim,)
    # before their final sum.
    noise_prior_minus_posterior = _negative_gamma_kl(
        parameters.noise_precision_shape,
        parameters.noise_precision_rate,
        prior_noise_precision_shape,
        prior_noise_precision_rate,
    ).sum()

    # Negative KL[q(d) || p(d)] for a zero-mean independent Gaussian prior.
    # Offset moments and prior precisions: (observation_dim,) -> scalar
    offset_second_moment = (
        parameters.offset_mean.square() + parameters.offset_std.square()
    )
    offset_prior_minus_posterior = (
        0.5
        * (
            1
            + torch.log(prior_offset_precision)
            + 2 * torch.log(parameters.offset_std)
            - prior_offset_precision * offset_second_moment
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
