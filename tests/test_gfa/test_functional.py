"""Test pure group factor analysis inference updates."""

from dataclasses import replace
from functools import partial

import pytest
import torch

from latents.data import GroupLayout
from latents.distributions import DiagonalGaussianPosterior, GammaPosterior
from latents.gfa.fitting.variational import GFAVariationalState
from latents.gfa.functional import (
    _apply_minimum_private_variance,
    gfa_cavi_step,
    gfa_elbo,
    infer_latent_posterior,
    update_ard_posterior,
    update_loading_posterior,
    update_noise_precision_posterior,
    update_offset_posterior,
)
from latents.observation.gaussian import (
    BayesianGaussianObservationPosterior,
    BayesianGaussianObservationPrior,
    GaussianLoadingPosterior,
)
from latents.state import StaticLatentPosterior


def _make_observation_posterior(
    *,
    dtype: torch.dtype = torch.float64,
    device: torch.device | str = "cpu",
    loading_mask: torch.Tensor | None = None,
) -> BayesianGaussianObservationPosterior:
    """Construct a nontrivial observation posterior for update tests."""
    group_layout = GroupLayout((3, 2))
    latent_dim = 2
    if loading_mask is None:
        loading_mask = torch.ones(
            group_layout.n_groups,
            latent_dim,
            dtype=torch.bool,
            device=device,
        )

    loading_mean = torch.tensor(
        [
            [0.8, -0.2],
            [0.1, 0.5],
            [-0.4, 0.3],
            [0.6, 0.2],
            [-0.1, 0.7],
        ],
        dtype=dtype,
        device=device,
    )
    covariance_factor = torch.tensor(
        [
            [[0.30, 0.00], [0.05, 0.25]],
            [[0.25, 0.00], [-0.02, 0.20]],
            [[0.20, 0.00], [0.04, 0.35]],
            [[0.15, 0.00], [0.01, 0.30]],
            [[0.28, 0.00], [-0.03, 0.22]],
        ],
        dtype=dtype,
        device=device,
    )
    return BayesianGaussianObservationPosterior(
        loading=GaussianLoadingPosterior(
            group_layout=group_layout,
            mean=loading_mean,
            # Gradient perturbations must remain within the posterior's
            # lower-triangular covariance-factor parameterization.
            covariance_factor=torch.tril(covariance_factor),
            loading_mask=loading_mask,
        ),
        ard=GammaPosterior(
            shape=torch.full(
                (group_layout.n_groups, latent_dim), 2.0, dtype=dtype, device=device
            ),
            rate=torch.ones(
                group_layout.n_groups, latent_dim, dtype=dtype, device=device
            ),
        ),
        offset=DiagonalGaussianPosterior(
            mean=torch.tensor([0.2, -0.1, 0.3, 0.0, -0.2], dtype=dtype, device=device),
            std=torch.full((group_layout.dim,), 0.1, dtype=dtype, device=device),
        ),
        noise_precision=GammaPosterior(
            shape=torch.tensor([3.0, 4.0, 5.0, 6.0, 7.0], dtype=dtype, device=device),
            rate=torch.tensor([1.5, 2.5, 2.0, 3.0, 3.5], dtype=dtype, device=device),
        ),
    )


def _make_observations(
    *,
    dtype: torch.dtype = torch.float64,
    device: torch.device | str = "cpu",
) -> torch.Tensor:
    """Construct feature-last observations for update tests."""
    return torch.tensor(
        [
            [1.0, -0.5, 0.2, 0.7, -1.0],
            [0.3, 0.8, -0.4, 1.2, 0.1],
            [-0.2, 0.4, 1.1, -0.6, 0.5],
        ],
        dtype=dtype,
        device=device,
    )


def _make_latent_posterior(
    *,
    n_samples: int = 3,
    latent_dim: int = 2,
    dtype: torch.dtype = torch.float64,
    device: torch.device | str = "cpu",
) -> StaticLatentPosterior:
    """Construct a nontrivial static latent posterior for update tests."""
    if (n_samples, latent_dim) == (3, 2):
        mean = torch.tensor(
            [[0.5, -0.2], [1.0, 0.3], [-0.4, 0.8]],
            dtype=dtype,
            device=device,
        )
        covariance_cholesky = torch.tensor(
            [[0.4, 0.0], [0.1, 0.3]],
            dtype=dtype,
            device=device,
        )
    else:
        mean = torch.ones(n_samples, latent_dim, dtype=dtype, device=device)
        covariance_cholesky = torch.eye(latent_dim, dtype=dtype, device=device)
    return StaticLatentPosterior(
        mean=mean,
        covariance_cholesky=covariance_cholesky,
    )


def _latent_update_for_gradcheck(
    observations: torch.Tensor,
    loading_mean: torch.Tensor,
    covariance_factor: torch.Tensor,
    offset_mean: torch.Tensor,
    noise_shape: torch.Tensor,
    noise_rate: torch.Tensor,
    *,
    observation_indices: tuple[int, ...] | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Expose differentiable update inputs to PyTorch gradient checking."""
    group_layout = GroupLayout((3, 2))
    latent_dim = loading_mean.shape[1]
    observation_posterior = BayesianGaussianObservationPosterior(
        loading=GaussianLoadingPosterior(
            group_layout=group_layout,
            mean=loading_mean,
            covariance_factor=covariance_factor,
            loading_mask=torch.ones(
                group_layout.n_groups,
                latent_dim,
                dtype=torch.bool,
                device=loading_mean.device,
            ),
        ),
        ard=GammaPosterior(
            shape=torch.ones(
                group_layout.n_groups,
                latent_dim,
                dtype=loading_mean.dtype,
                device=loading_mean.device,
            ),
            rate=torch.ones(
                group_layout.n_groups,
                latent_dim,
                dtype=loading_mean.dtype,
                device=loading_mean.device,
            ),
        ),
        offset=DiagonalGaussianPosterior(
            mean=offset_mean,
            std=torch.ones_like(offset_mean),
        ),
        noise_precision=GammaPosterior(shape=noise_shape, rate=noise_rate),
    )
    posterior = infer_latent_posterior(
        observations,
        observation_posterior,
        observation_indices=observation_indices,
    )
    return posterior.mean, posterior.covariance_cholesky


def _loading_update_for_gradcheck(
    observations: torch.Tensor,
    latent_mean: torch.Tensor,
    latent_covariance_cholesky: torch.Tensor,
    ard_shape: torch.Tensor,
    ard_rate: torch.Tensor,
    offset_mean: torch.Tensor,
    noise_shape: torch.Tensor,
    noise_rate: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Expose differentiable loading-update inputs to gradient checking."""
    reference = _make_observation_posterior()
    observation_posterior = BayesianGaussianObservationPosterior(
        loading=reference.loading,
        ard=GammaPosterior(shape=ard_shape, rate=ard_rate),
        offset=DiagonalGaussianPosterior(
            mean=offset_mean,
            std=reference.offset.std,
        ),
        noise_precision=GammaPosterior(shape=noise_shape, rate=noise_rate),
    )
    latent_posterior = StaticLatentPosterior(
        mean=latent_mean,
        # Numerical perturbations must remain within the Cholesky
        # parameterization used by the latent posterior.
        covariance_cholesky=torch.tril(latent_covariance_cholesky),
    )
    posterior = update_loading_posterior(
        observations,
        observation_posterior,
        latent_posterior,
    )
    return posterior.mean, posterior.covariance_factor


def _make_observation_prior(
    *,
    group_layout: GroupLayout | None = None,
    latent_dim: int = 2,
    dtype: torch.dtype = torch.float64,
    device: torch.device | str = "cpu",
    loading_mask: torch.Tensor | None = None,
) -> BayesianGaussianObservationPrior:
    """Construct an observation prior for functional-update tests."""
    if group_layout is None:
        group_layout = GroupLayout((3, 2))
    group_latent_shape = (group_layout.n_groups, latent_dim)
    observation_shape = (group_layout.dim,)
    if loading_mask is None:
        loading_mask = torch.ones(
            group_latent_shape,
            dtype=torch.bool,
            device=device,
        )
    return BayesianGaussianObservationPrior(
        group_layout=group_layout,
        ard_shape=torch.full(group_latent_shape, 1.5, dtype=dtype, device=device),
        ard_rate=torch.full(group_latent_shape, 0.75, dtype=dtype, device=device),
        offset_precision=torch.ones(observation_shape, dtype=dtype, device=device),
        noise_precision_shape=torch.ones(observation_shape, dtype=dtype, device=device),
        noise_precision_rate=torch.ones(observation_shape, dtype=dtype, device=device),
        loading_mask=loading_mask,
    )


def _make_variational_state(
    *,
    dtype: torch.dtype = torch.float64,
    device: torch.device | str = "cpu",
    loading_mask: torch.Tensor | None = None,
) -> GFAVariationalState:
    """Construct a complete nontrivial variational state for update tests."""
    return GFAVariationalState(
        observation_posterior=_make_observation_posterior(
            dtype=dtype,
            device=device,
            loading_mask=loading_mask,
        ),
        latent_posterior=_make_latent_posterior(dtype=dtype, device=device),
    )


def _assert_variational_states_close(
    actual_variational_state: GFAVariationalState,
    expected_variational_state: GFAVariationalState,
) -> None:
    """Assert equality of every numerical variational-state component."""
    actual_observation_posterior = actual_variational_state.observation_posterior
    expected_observation_posterior = expected_variational_state.observation_posterior
    tensor_pairs = (
        (
            actual_observation_posterior.loading.mean,
            expected_observation_posterior.loading.mean,
        ),
        (
            actual_observation_posterior.loading.covariance_factor,
            expected_observation_posterior.loading.covariance_factor,
        ),
        (
            actual_observation_posterior.ard.shape,
            expected_observation_posterior.ard.shape,
        ),
        (
            actual_observation_posterior.ard.rate,
            expected_observation_posterior.ard.rate,
        ),
        (
            actual_observation_posterior.offset.mean,
            expected_observation_posterior.offset.mean,
        ),
        (
            actual_observation_posterior.offset.std,
            expected_observation_posterior.offset.std,
        ),
        (
            actual_observation_posterior.noise_precision.shape,
            expected_observation_posterior.noise_precision.shape,
        ),
        (
            actual_observation_posterior.noise_precision.rate,
            expected_observation_posterior.noise_precision.rate,
        ),
        (
            actual_variational_state.latent_posterior.mean,
            expected_variational_state.latent_posterior.mean,
        ),
        (
            actual_variational_state.latent_posterior.covariance_cholesky,
            expected_variational_state.latent_posterior.covariance_cholesky,
        ),
    )
    for actual_tensor, expected_tensor in tensor_pairs:
        torch.testing.assert_close(actual_tensor, expected_tensor)
    assert torch.equal(
        actual_observation_posterior.loading.loading_mask,
        expected_observation_posterior.loading.loading_mask,
    )


def _ard_update_for_gradcheck(
    loading_mean: torch.Tensor,
    covariance_factor: torch.Tensor,
    ard_shape: torch.Tensor,
    ard_rate: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Expose differentiable ARD-update inputs to gradient checking."""
    group_layout = GroupLayout((3, 2))
    loading_posterior = GaussianLoadingPosterior(
        group_layout=group_layout,
        mean=loading_mean,
        # Numerical perturbations must remain within the lower-triangular
        # covariance-factor parameterization.
        covariance_factor=torch.tril(covariance_factor),
        loading_mask=torch.ones(
            group_layout.n_groups,
            loading_mean.shape[1],
            dtype=torch.bool,
            device=loading_mean.device,
        ),
    )
    reference = _make_observation_prior()
    observation_prior = BayesianGaussianObservationPrior(
        group_layout=group_layout,
        ard_shape=ard_shape,
        ard_rate=ard_rate,
        offset_precision=reference.offset_precision,
        noise_precision_shape=reference.noise_precision_shape,
        noise_precision_rate=reference.noise_precision_rate,
        loading_mask=reference.loading_mask,
    )
    posterior = update_ard_posterior(loading_posterior, observation_prior)
    return posterior.shape, posterior.rate


def _offset_update_for_gradcheck(
    observations: torch.Tensor,
    loading_mean: torch.Tensor,
    latent_mean: torch.Tensor,
    noise_shape: torch.Tensor,
    noise_rate: torch.Tensor,
    offset_precision: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Expose differentiable offset-update inputs to gradient checking."""
    observation_reference = _make_observation_posterior()
    observation_posterior = BayesianGaussianObservationPosterior(
        loading=GaussianLoadingPosterior(
            group_layout=observation_reference.group_layout,
            mean=loading_mean,
            covariance_factor=observation_reference.loading.covariance_factor,
            loading_mask=observation_reference.loading.loading_mask,
        ),
        ard=observation_reference.ard,
        offset=observation_reference.offset,
        noise_precision=GammaPosterior(shape=noise_shape, rate=noise_rate),
    )
    latent_reference = _make_latent_posterior()
    latent_posterior = StaticLatentPosterior(
        mean=latent_mean,
        covariance_cholesky=latent_reference.covariance_cholesky,
    )
    prior_reference = _make_observation_prior()
    observation_prior = BayesianGaussianObservationPrior(
        group_layout=prior_reference.group_layout,
        ard_shape=prior_reference.ard_shape,
        ard_rate=prior_reference.ard_rate,
        offset_precision=offset_precision,
        noise_precision_shape=prior_reference.noise_precision_shape,
        noise_precision_rate=prior_reference.noise_precision_rate,
        loading_mask=prior_reference.loading_mask,
    )
    posterior = update_offset_posterior(
        observations,
        observation_posterior,
        latent_posterior,
        observation_prior,
    )
    return posterior.mean, posterior.std


def _noise_precision_update_for_gradcheck(
    observations: torch.Tensor,
    loading_mean: torch.Tensor,
    loading_covariance_factor: torch.Tensor,
    offset_mean: torch.Tensor,
    offset_std: torch.Tensor,
    latent_mean: torch.Tensor,
    latent_covariance_cholesky: torch.Tensor,
    prior_shape: torch.Tensor,
    prior_rate: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Expose differentiable noise-update inputs to gradient checking."""
    observation_reference = _make_observation_posterior()
    observation_posterior = BayesianGaussianObservationPosterior(
        loading=GaussianLoadingPosterior(
            group_layout=observation_reference.group_layout,
            mean=loading_mean,
            # Numerical perturbations must remain within the lower-triangular
            # covariance-factor parameterization.
            covariance_factor=torch.tril(loading_covariance_factor),
            loading_mask=observation_reference.loading.loading_mask,
        ),
        ard=observation_reference.ard,
        offset=DiagonalGaussianPosterior(mean=offset_mean, std=offset_std),
        noise_precision=observation_reference.noise_precision,
    )
    latent_posterior = StaticLatentPosterior(
        mean=latent_mean,
        # Numerical perturbations must remain within the Cholesky
        # parameterization used by the latent posterior.
        covariance_cholesky=torch.tril(latent_covariance_cholesky),
    )
    prior_reference = _make_observation_prior()
    observation_prior = BayesianGaussianObservationPrior(
        group_layout=prior_reference.group_layout,
        ard_shape=prior_reference.ard_shape,
        ard_rate=prior_reference.ard_rate,
        offset_precision=prior_reference.offset_precision,
        noise_precision_shape=prior_shape,
        noise_precision_rate=prior_rate,
        loading_mask=prior_reference.loading_mask,
    )
    posterior = update_noise_precision_posterior(
        observations,
        observation_posterior,
        latent_posterior,
        observation_prior,
    )
    return posterior.shape, posterior.rate


def _minimum_private_variance_for_gradcheck(
    shape: torch.Tensor,
    rate: torch.Tensor,
    minimum_private_variance: torch.Tensor,
) -> torch.Tensor:
    """Expose differentiable variance-floor inputs to gradient checking."""
    posterior = GammaPosterior(shape=shape, rate=rate)
    return _apply_minimum_private_variance(
        posterior,
        minimum_private_variance,
    ).rate


def _gfa_cavi_step_for_gradcheck(observations: torch.Tensor) -> torch.Tensor:
    """Expose the complete differentiable update cycle to gradient checking."""
    variational_state = gfa_cavi_step(
        observations,
        _make_variational_state(),
        _make_observation_prior(),
    )
    observation_posterior = variational_state.observation_posterior

    # Component updates already check their complete Jacobians. This scalar
    # combines every observation-dependent coordinate to verify that composing
    # them into a complete cycle preserves the end-to-end autograd graph.
    return (
        observation_posterior.loading.mean.sum()
        + observation_posterior.loading.covariance_factor.sum()
        + observation_posterior.ard.rate.sum()
        + observation_posterior.offset.mean.sum()
        + observation_posterior.offset.std.sum()
        + observation_posterior.noise_precision.rate.sum()
        + variational_state.latent_posterior.mean.sum()
        + variational_state.latent_posterior.covariance_cholesky.sum()
    )


def _reference_reconstruction_error(
    observations: torch.Tensor,
    variational_state: GFAVariationalState,
) -> torch.Tensor:
    """Compute reconstruction error from scalar posterior expectations."""
    observation_posterior = variational_state.observation_posterior
    latent_posterior = variational_state.latent_posterior
    # covariance_cholesky: (latent_dim, latent_dim) ->
    # latent_covariance: (latent_dim, latent_dim)
    latent_covariance = (
        latent_posterior.covariance_cholesky @ latent_posterior.covariance_cholesky.mT
    )
    errors = observations.new_zeros(variational_state.observation_dim)

    # Scalar loops intentionally provide an oracle independent of the batched
    # reconstruction decomposition used by the production implementation. For
    # each observation, expand E[(y - d - c^T x)^2] directly in raw moments.
    for observation_index in range(variational_state.observation_dim):
        loading_mean = observation_posterior.loading.mean[observation_index]
        loading_second_moment = observation_posterior.loading.second_moment[
            observation_index
        ]
        offset_mean = observation_posterior.offset.mean[observation_index]
        offset_second_moment = observation_posterior.offset.second_moment[
            observation_index
        ]
        for sample_index in range(variational_state.n_samples):
            latent_mean = latent_posterior.mean[sample_index]
            latent_second_moment = latent_covariance + (
                latent_mean.unsqueeze(-1) * latent_mean.unsqueeze(-2)
            )
            projection_mean = torch.dot(loading_mean, latent_mean)
            # E[(c^T x)^2] contracts the two latent-by-latent second moments.
            projection_second_moment = torch.sum(
                loading_second_moment * latent_second_moment
            )
            value = observations[sample_index, observation_index]
            errors[observation_index] = errors[observation_index] + (
                value.square()
                - 2 * value * (offset_mean + projection_mean)
                + offset_second_moment
                + 2 * offset_mean * projection_mean
                + projection_second_moment
            )

    return errors


def _reference_gfa_elbo(
    observations: torch.Tensor,
    variational_state: GFAVariationalState,
    observation_prior: BayesianGaussianObservationPrior,
) -> torch.Tensor:
    """Compute the ELBO using PyTorch distribution identities."""
    observation_posterior = variational_state.observation_posterior
    latent_posterior = variational_state.latent_posterior
    loading_posterior = observation_posterior.loading
    log_two_pi = observations.new_tensor(2 * torch.pi).log()
    reconstruction_error = _reference_reconstruction_error(
        observations,
        variational_state,
    )
    # Expected log p(Y | X, C, d, phi), with the remaining quantities averaged
    # under their variational posteriors.
    # reconstruction_error, E[phi]: (observation_dim,) -> scalar
    expected_log_likelihood = (
        -0.5
        * variational_state.n_samples
        * variational_state.observation_dim
        * log_two_pi
        + 0.5
        * variational_state.n_samples
        * observation_posterior.noise_precision.expected_log.sum()
        - 0.5
        * (observation_posterior.noise_precision.mean * reconstruction_error).sum()
    )

    # Ordinary prior-posterior contributions are negative KL divergences,
    # evaluated independently through torch.distributions.
    standard_latent = torch.distributions.MultivariateNormal(
        torch.zeros(
            variational_state.latent_dim,
            dtype=variational_state.dtype,
            device=variational_state.device,
        ),
        scale_tril=torch.eye(
            variational_state.latent_dim,
            dtype=variational_state.dtype,
            device=variational_state.device,
        ),
    )
    latent_distribution = torch.distributions.MultivariateNormal(
        latent_posterior.mean,
        scale_tril=latent_posterior.covariance_cholesky,
    )
    latent_term = -torch.distributions.kl_divergence(
        latent_distribution,
        standard_latent,
    ).sum()

    loading_term = observations.new_zeros(())
    for group_index, group_slice in enumerate(variational_state.group_layout.slices):
        active = loading_posterior.loading_mask[group_index]
        if not torch.any(active):
            continue
        for observation_index in range(group_slice.start, group_slice.stop):
            # Selecting the active subspace avoids constructing a singular
            # full-space MultivariateNormal from the zero-padded factor.
            # (latent_dim, latent_dim) -> (active_dim, active_dim)
            active_factor = loading_posterior.covariance_factor[observation_index][
                active
            ][:, active]
            loading_distribution = torch.distributions.MultivariateNormal(
                loading_posterior.mean[observation_index, active],
                scale_tril=active_factor,
            )
            # This remains a negative KL contribution. The hierarchical prior
            # supplies E[log p(c | alpha)], while MultivariateNormal supplies
            # the entropy -E[log q(c)].
            expected_log_prior = 0.5 * (
                observation_posterior.ard.expected_log[group_index, active].sum()
                - active.sum() * log_two_pi
                - (
                    observation_posterior.ard.mean[group_index, active]
                    * loading_posterior.second_moment[observation_index].diagonal()[
                        active
                    ]
                ).sum()
            )
            loading_term = (
                loading_term + expected_log_prior + loading_distribution.entropy()
            )

    ard_posterior = torch.distributions.Gamma(
        observation_posterior.ard.shape,
        observation_posterior.ard.rate,
    )
    ard_prior = torch.distributions.Gamma(
        observation_prior.ard_shape,
        observation_prior.ard_rate,
    )
    ard_kl = torch.distributions.kl_divergence(ard_posterior, ard_prior)
    ard_term = -ard_kl[loading_posterior.loading_mask].sum()

    noise_posterior = torch.distributions.Gamma(
        observation_posterior.noise_precision.shape,
        observation_posterior.noise_precision.rate,
    )
    noise_prior = torch.distributions.Gamma(
        observation_prior.noise_precision_shape,
        observation_prior.noise_precision_rate,
    )
    noise_term = -torch.distributions.kl_divergence(
        noise_posterior,
        noise_prior,
    ).sum()

    offset_posterior = torch.distributions.Normal(
        observation_posterior.offset.mean,
        observation_posterior.offset.std,
    )
    offset_prior = torch.distributions.Normal(
        torch.zeros_like(observation_posterior.offset.mean),
        observation_prior.offset_precision.rsqrt(),
    )
    offset_term = -torch.distributions.kl_divergence(
        offset_posterior,
        offset_prior,
    ).sum()

    return (
        expected_log_likelihood
        + latent_term
        + loading_term
        + ard_term
        + noise_term
        + offset_term
    )


def _gfa_elbo_for_gradcheck(
    observations: torch.Tensor,
    loading_mean: torch.Tensor,
    loading_covariance_factor: torch.Tensor,
    ard_shape: torch.Tensor,
    ard_rate: torch.Tensor,
    offset_mean: torch.Tensor,
    offset_std: torch.Tensor,
    noise_shape: torch.Tensor,
    noise_rate: torch.Tensor,
    latent_mean: torch.Tensor,
    latent_covariance_cholesky: torch.Tensor,
    prior_ard_shape: torch.Tensor,
    prior_ard_rate: torch.Tensor,
    prior_offset_precision: torch.Tensor,
    prior_noise_shape: torch.Tensor,
    prior_noise_rate: torch.Tensor,
) -> torch.Tensor:
    """Expose all continuous ELBO inputs to gradient checking."""
    reference_variational_state = _make_variational_state()
    loading_posterior = GaussianLoadingPosterior(
        group_layout=reference_variational_state.group_layout,
        mean=loading_mean,
        # Gradcheck perturbations must remain in the lower-triangular
        # covariance-factor parameterization.
        covariance_factor=torch.tril(loading_covariance_factor),
        loading_mask=(
            reference_variational_state.observation_posterior.loading.loading_mask
        ),
    )
    observation_posterior = BayesianGaussianObservationPosterior(
        loading=loading_posterior,
        ard=GammaPosterior(shape=ard_shape, rate=ard_rate),
        offset=DiagonalGaussianPosterior(mean=offset_mean, std=offset_std),
        noise_precision=GammaPosterior(shape=noise_shape, rate=noise_rate),
    )
    latent_posterior = StaticLatentPosterior(
        mean=latent_mean,
        covariance_cholesky=torch.tril(latent_covariance_cholesky),
    )
    variational_state = GFAVariationalState(
        observation_posterior=observation_posterior,
        latent_posterior=latent_posterior,
    )
    observation_prior = BayesianGaussianObservationPrior(
        group_layout=reference_variational_state.group_layout,
        ard_shape=prior_ard_shape,
        ard_rate=prior_ard_rate,
        offset_precision=prior_offset_precision,
        noise_precision_shape=prior_noise_shape,
        noise_precision_rate=prior_noise_rate,
        loading_mask=(
            reference_variational_state.observation_posterior.loading.loading_mask
        ),
    )
    return gfa_elbo(observations, variational_state, observation_prior)


class TestInferLatentPosterior:
    """Tests for static latent inference."""

    def test_matches_independent_linear_gaussian_calculation(self) -> None:
        """Posterior statistics agree with direct precision inversion."""
        observations = _make_observations()
        observation_posterior = _make_observation_posterior()
        loading = observation_posterior.loading
        noise_precision = observation_posterior.noise_precision.mean

        expected_precision = torch.eye(2, dtype=torch.float64) + torch.einsum(
            # noise precision: (observation_dim,), loading moments:
            # (observation_dim, latent_dim, latent_dim) -> (latent_dim, latent_dim)
            "d,dij->ij",
            noise_precision,
            loading.second_moment,
        )
        expected_covariance = torch.linalg.inv(expected_precision)
        expected_mean = (
            ((observations - observation_posterior.offset.mean) * noise_precision)
            @ loading.mean
            @ expected_covariance
        )

        posterior = infer_latent_posterior(observations, observation_posterior)

        assert posterior.mean.shape == (3, 2)
        assert posterior.covariance_cholesky.shape == (2, 2)
        torch.testing.assert_close(posterior.mean, expected_mean)
        torch.testing.assert_close(posterior.covariance[0], expected_covariance)

    def test_selected_dimensions_match_independent_calculation(self) -> None:
        """Selected dimensions produce the corresponding Gaussian posterior."""
        observation_posterior = _make_observation_posterior()
        observation_indices = (0, 3, 4)
        index = torch.tensor(observation_indices)
        observations = _make_observations().index_select(1, index)
        loading_mean = observation_posterior.loading.mean.index_select(0, index)
        loading_second_moment = (
            observation_posterior.loading.second_moment.index_select(0, index)
        )
        offset_mean = observation_posterior.offset.mean.index_select(0, index)
        noise_precision = observation_posterior.noise_precision.mean.index_select(
            0, index
        )

        # The selected rows span both structural groups but exclude the middle
        # rows of the complete observation model.
        expected_precision = torch.eye(2, dtype=torch.float64) + torch.einsum(
            "d,dij->ij",
            noise_precision,
            loading_second_moment,
        )
        expected_covariance = torch.linalg.inv(expected_precision)
        expected_mean = (
            ((observations - offset_mean) * noise_precision)
            @ loading_mean
            @ expected_covariance
        )

        posterior = infer_latent_posterior(
            observations,
            observation_posterior,
            observation_indices=observation_indices,
        )

        torch.testing.assert_close(posterior.mean, expected_mean)
        torch.testing.assert_close(posterior.covariance[0], expected_covariance)

    def test_selecting_all_dimensions_matches_default(self) -> None:
        """An explicit complete selection agrees with the default path."""
        observations = _make_observations()
        observation_posterior = _make_observation_posterior()

        default = infer_latent_posterior(observations, observation_posterior)
        selected = infer_latent_posterior(
            observations,
            observation_posterior,
            observation_indices=tuple(range(observation_posterior.observation_dim)),
        )

        torch.testing.assert_close(selected.mean, default.mean)
        torch.testing.assert_close(
            selected.covariance_cholesky,
            default.covariance_cholesky,
        )

    def test_structural_loading_mask_matches_explicit_zero_blocks(self) -> None:
        """Inactive loading blocks have exactly the zero-loading limiting effect."""
        observations = _make_observations()
        loading_mask = torch.tensor([[True, False], [True, True]])
        masked_posterior = _make_observation_posterior(loading_mask=loading_mask)

        observation_mask = masked_posterior.loading.observation_loading_mask
        # Apply the vector mask to both latent axes of each row covariance.
        # (observation_dim, latent_dim) ->
        # (observation_dim, latent_dim, latent_dim)
        factor_mask = observation_mask.unsqueeze(-1) & observation_mask.unsqueeze(-2)
        unmasked_reference = _make_observation_posterior()
        zero_loading_mean = torch.where(
            observation_mask,
            unmasked_reference.loading.mean,
            torch.zeros_like(unmasked_reference.loading.mean),
        )
        zero_covariance_factor = torch.where(
            factor_mask,
            unmasked_reference.loading.covariance_factor,
            torch.zeros_like(unmasked_reference.loading.covariance_factor),
        )
        zero_loading_second_moment = (
            zero_covariance_factor @ zero_covariance_factor.mT
            + zero_loading_mean.unsqueeze(-1) * zero_loading_mean.unsqueeze(-2)
        )
        noise_precision = unmasked_reference.noise_precision.mean
        expected_precision = torch.eye(2, dtype=torch.float64) + torch.einsum(
            "d,dij->ij",
            noise_precision,
            zero_loading_second_moment,
        )
        expected_covariance = torch.linalg.inv(expected_precision)
        expected_mean = (
            ((observations - unmasked_reference.offset.mean) * noise_precision)
            @ zero_loading_mean
            @ expected_covariance
        )

        actual = infer_latent_posterior(observations, masked_posterior)

        torch.testing.assert_close(actual.mean, expected_mean)
        torch.testing.assert_close(actual.covariance[0], expected_covariance)

    @pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
    def test_preserves_dtype_and_device(self, dtype: torch.dtype) -> None:
        """Inference preserves the observation dtype and device."""
        posterior = infer_latent_posterior(
            _make_observations(dtype=dtype),
            _make_observation_posterior(dtype=dtype),
        )

        assert posterior.mean.dtype == dtype
        assert posterior.covariance_cholesky.dtype == dtype
        assert posterior.mean.device.type == "cpu"
        assert posterior.covariance_cholesky.device.type == "cpu"

    def test_passes_autograd_gradcheck(self) -> None:
        """Posterior statistics have correct local derivatives."""
        observations = _make_observations().requires_grad_()
        reference = _make_observation_posterior()
        loading_mean = reference.loading.mean.detach().requires_grad_()
        covariance_factor = (
            reference.loading.covariance_factor.detach().requires_grad_()
        )
        offset_mean = reference.offset.mean.detach().requires_grad_()
        noise_shape = reference.noise_precision.shape.detach().requires_grad_()
        noise_rate = reference.noise_precision.rate.detach().requires_grad_()

        assert torch.autograd.gradcheck(
            _latent_update_for_gradcheck,
            (
                observations,
                loading_mean,
                covariance_factor,
                offset_mean,
                noise_shape,
                noise_rate,
            ),
        )

    def test_selected_dimensions_pass_autograd_gradcheck(self) -> None:
        """Subset inference has correct derivatives for selected parameters."""
        observation_indices = (0, 3, 4)
        index = torch.tensor(observation_indices)
        observations = _make_observations().index_select(1, index).requires_grad_()
        reference = _make_observation_posterior()
        loading_mean = reference.loading.mean.detach().requires_grad_()
        covariance_factor = (
            reference.loading.covariance_factor.detach().requires_grad_()
        )
        offset_mean = reference.offset.mean.detach().requires_grad_()
        noise_shape = reference.noise_precision.shape.detach().requires_grad_()
        noise_rate = reference.noise_precision.rate.detach().requires_grad_()

        assert torch.autograd.gradcheck(
            partial(
                _latent_update_for_gradcheck,
                observation_indices=observation_indices,
            ),
            (
                observations,
                loading_mean,
                covariance_factor,
                offset_mean,
                noise_shape,
                noise_rate,
            ),
        )


class TestInferLatentPosteriorValidation:
    """Tests for latent-inference input validation."""

    @pytest.mark.parametrize(
        "observations", [object(), torch.ones(2, 5, dtype=torch.int64)]
    )
    def test_rejects_invalid_observation_type(self, observations: object) -> None:
        """Observations must be a floating-point tensor."""
        with pytest.raises(TypeError, match="observations must be a"):
            infer_latent_posterior(
                observations,  # type: ignore[arg-type]
                _make_observation_posterior(),
            )

    def test_rejects_invalid_posterior_type(self) -> None:
        """The parameter posterior must have the prescribed type."""
        with pytest.raises(TypeError, match="observation_posterior must be a"):
            infer_latent_posterior(
                _make_observations(),
                object(),  # type: ignore[arg-type]
            )

    @pytest.mark.parametrize(
        ("observations", "match"),
        [
            (torch.ones(5), "must have shape"),
            (torch.ones(2, 3, 5), "must have shape"),
            (torch.ones(0, 5), "at least one sample"),
            (torch.ones(2, 4), "dimensions selected"),
        ],
    )
    def test_rejects_incompatible_observation_shape(
        self,
        observations: torch.Tensor,
        match: str,
    ) -> None:
        """Observations must follow the feature-last static shape contract."""
        with pytest.raises(ValueError, match=match):
            infer_latent_posterior(
                observations.to(torch.float64),
                _make_observation_posterior(),
            )

    @pytest.mark.parametrize(
        "observation_indices",
        [
            [0, 1],
            (0, 1.0),
            (0, True),
        ],
    )
    def test_rejects_invalid_index_types(self, observation_indices: object) -> None:
        """Observation indices must be represented by a tuple of integers."""
        with pytest.raises(TypeError, match="observation_indices"):
            infer_latent_posterior(
                _make_observations()[:, :2],
                _make_observation_posterior(),
                observation_indices=observation_indices,  # type: ignore[arg-type]
            )

    @pytest.mark.parametrize(
        ("observation_indices", "match"),
        [
            ((), "at least one"),
            ((0, 3, 2), "strictly increasing"),
            ((0, 2, 2), "strictly increasing"),
            ((-1, 2), "within the observation model"),
            ((0, 5), "within the observation model"),
        ],
    )
    def test_rejects_invalid_index_values(
        self,
        observation_indices: tuple[int, ...],
        match: str,
    ) -> None:
        """Observation indices must define a valid ordered subset."""
        with pytest.raises(ValueError, match=match):
            infer_latent_posterior(
                _make_observations()[:, : len(observation_indices)],
                _make_observation_posterior(),
                observation_indices=observation_indices,
            )

    def test_rejects_selected_dimension_mismatch(self) -> None:
        """Every supplied observation column must map to one selected index."""
        with pytest.raises(ValueError, match="dimensions selected"):
            infer_latent_posterior(
                _make_observations()[:, :2],
                _make_observation_posterior(),
                observation_indices=(0, 2, 4),
            )

    def test_rejects_mismatched_dtype(self) -> None:
        """Observations and parameter posterior must share one dtype."""
        with pytest.raises(ValueError, match="identical dtypes"):
            infer_latent_posterior(
                _make_observations(dtype=torch.float32),
                _make_observation_posterior(dtype=torch.float64),
            )

    def test_rejects_mismatched_device(self) -> None:
        """Observations and parameter posterior must reside on one device."""
        with pytest.raises(ValueError, match="same device"):
            infer_latent_posterior(
                _make_observations(device="meta"),
                _make_observation_posterior(),
            )


class TestUpdateLoadingPosterior:
    """Tests for the grouped loading coordinate update."""

    def test_matches_independent_fully_active_calculation(self) -> None:
        """Posterior statistics agree with batched direct inversion."""
        observations = _make_observations()
        observation_posterior = _make_observation_posterior()
        latent_posterior = _make_latent_posterior()
        noise_precision = observation_posterior.noise_precision.mean
        ard_mean = observation_posterior.ard.mean
        # Repeat the two group-level rows across their 3 and 2 observation rows.
        # (n_groups, latent_dim) -> (observation_dim, latent_dim)
        observation_ard_mean = torch.cat(
            (
                ard_mean[0].expand(3, -1),
                ard_mean[1].expand(2, -1),
            )
        )
        # noise precision: (observation_dim,) ->
        # (observation_dim, 1, 1) for the row-wise precision batch
        expected_precision = torch.diag_embed(observation_ard_mean) + (
            noise_precision[:, None, None] * latent_posterior.summed_second_moment
        )
        expected_covariance = torch.linalg.inv(expected_precision)
        # centered observations: (n_samples, observation_dim), latent mean:
        # (n_samples, latent_dim) -> (observation_dim, latent_dim)
        observation_latent_cross = (
            observations - observation_posterior.offset.mean
        ).mT @ latent_posterior.mean
        expected_mean = noise_precision[:, None] * torch.einsum(
            "dij,dj->di",
            expected_covariance,
            observation_latent_cross,
        )

        posterior = update_loading_posterior(
            observations,
            observation_posterior,
            latent_posterior,
        )

        assert posterior.mean.shape == (5, 2)
        assert posterior.covariance_factor.shape == (5, 2, 2)
        torch.testing.assert_close(posterior.mean, expected_mean)
        torch.testing.assert_close(posterior.covariance, expected_covariance)

    def test_mask_matches_reduced_active_subspace_updates(self) -> None:
        """Fixed-size masked solves equal explicit active-coordinate solves."""
        observations = _make_observations()
        loading_mask = torch.tensor([[True, False], [True, True]])
        observation_posterior = _make_observation_posterior(loading_mask=loading_mask)
        latent_posterior = _make_latent_posterior()
        posterior = update_loading_posterior(
            observations,
            observation_posterior,
            latent_posterior,
        )

        observation_mask = posterior.observation_loading_mask
        noise_precision = observation_posterior.noise_precision.mean
        observation_latent_cross = (
            observations - observation_posterior.offset.mean
        ).mT @ latent_posterior.mean
        expected_mean = torch.zeros_like(posterior.mean)
        expected_covariance = torch.zeros_like(posterior.covariance)

        # Solving each reduced active subspace independently provides a reference
        # distinct from the fixed-size masked system used in production.
        for observation_index in range(posterior.observation_dim):
            group_index = 0 if observation_index < 3 else 1
            active = observation_mask[observation_index]
            active_precision = torch.diag(
                observation_posterior.ard.mean[group_index, active]
            ) + (
                noise_precision[observation_index]
                * latent_posterior.summed_second_moment[active][:, active]
            )
            active_covariance = torch.linalg.inv(active_precision)
            active_mean = (
                noise_precision[observation_index]
                * active_covariance
                @ observation_latent_cross[observation_index, active]
            )
            expected_mean[observation_index, active] = active_mean
            # The Boolean outer product selects the active-by-active block in
            # the full covariance without assuming contiguous active indices.
            expected_covariance[observation_index][
                active[:, None] & active[None, :]
            ] = active_covariance.ravel()

        matrix_mask = observation_mask.unsqueeze(-1) & observation_mask.unsqueeze(-2)
        torch.testing.assert_close(posterior.mean, expected_mean)
        torch.testing.assert_close(posterior.covariance, expected_covariance)
        assert torch.count_nonzero(posterior.mean[~observation_mask]) == 0
        assert torch.count_nonzero(posterior.covariance[~matrix_mask]) == 0

    def test_inactive_ard_parameters_have_zero_gradients(self) -> None:
        """Masked loading statistics do not depend on inactive ARD inputs."""
        loading_mask = torch.tensor([[True, False], [True, True]])
        reference = _make_observation_posterior(loading_mask=loading_mask)
        ard_shape = torch.tensor(
            [[2.0, 3.0], [4.0, 5.0]],
            dtype=torch.float64,
            requires_grad=True,
        )
        ard_rate = torch.tensor(
            [[1.0, 1.5], [2.0, 2.5]],
            dtype=torch.float64,
            requires_grad=True,
        )
        observation_posterior = BayesianGaussianObservationPosterior(
            loading=reference.loading,
            ard=GammaPosterior(shape=ard_shape, rate=ard_rate),
            offset=reference.offset,
            noise_precision=reference.noise_precision,
        )

        posterior = update_loading_posterior(
            _make_observations(),
            observation_posterior,
            _make_latent_posterior(),
        )
        shape_gradient, rate_gradient = torch.autograd.grad(
            posterior.mean.sum() + posterior.covariance.sum(),
            (ard_shape, ard_rate),
        )

        assert torch.count_nonzero(shape_gradient[~loading_mask]) == 0
        assert torch.count_nonzero(rate_gradient[~loading_mask]) == 0
        assert torch.all(torch.isfinite(shape_gradient[loading_mask]))
        assert torch.all(torch.isfinite(rate_gradient[loading_mask]))
        assert torch.all(shape_gradient[loading_mask] != 0)
        assert torch.all(rate_gradient[loading_mask] != 0)

    @pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
    def test_preserves_dtype_and_device(self, dtype: torch.dtype) -> None:
        """The update preserves the shared input dtype and device."""
        posterior = update_loading_posterior(
            _make_observations(dtype=dtype),
            _make_observation_posterior(dtype=dtype),
            _make_latent_posterior(dtype=dtype),
        )

        assert posterior.mean.dtype == dtype
        assert posterior.covariance_factor.dtype == dtype
        assert posterior.mean.device.type == "cpu"
        assert posterior.covariance_factor.device.type == "cpu"

    def test_does_not_mutate_inputs(self) -> None:
        """The functional update leaves every source tensor unchanged."""
        observations = _make_observations()
        observation_posterior = _make_observation_posterior()
        latent_posterior = _make_latent_posterior()
        source_tensors = (
            observations,
            observation_posterior.loading.mean,
            observation_posterior.ard.shape,
            observation_posterior.offset.mean,
            observation_posterior.noise_precision.shape,
            latent_posterior.mean,
            latent_posterior.covariance_cholesky,
        )
        original_values = tuple(tensor.clone() for tensor in source_tensors)

        update_loading_posterior(
            observations,
            observation_posterior,
            latent_posterior,
        )

        for tensor, original in zip(source_tensors, original_values, strict=True):
            torch.testing.assert_close(tensor, original)

    def test_passes_autograd_gradcheck(self) -> None:
        """Loading posterior statistics have correct local derivatives."""
        observations = _make_observations().requires_grad_()
        latent_posterior = _make_latent_posterior()
        observation_posterior = _make_observation_posterior()
        inputs = (
            observations,
            latent_posterior.mean.detach().requires_grad_(),
            latent_posterior.covariance_cholesky.detach().requires_grad_(),
            observation_posterior.ard.shape.detach().requires_grad_(),
            observation_posterior.ard.rate.detach().requires_grad_(),
            observation_posterior.offset.mean.detach().requires_grad_(),
            observation_posterior.noise_precision.shape.detach().requires_grad_(),
            observation_posterior.noise_precision.rate.detach().requires_grad_(),
        )

        assert torch.autograd.gradcheck(_loading_update_for_gradcheck, inputs)


class TestUpdateLoadingPosteriorValidation:
    """Tests for loading-update input validation."""

    @pytest.mark.parametrize(
        ("field", "value", "match"),
        [
            ("observations", object(), "observations must be a"),
            (
                "observations",
                torch.ones(3, 5, dtype=torch.int64),
                "floating-point tensor",
            ),
            (
                "observation_posterior",
                object(),
                "observation_posterior must be a",
            ),
            ("latent_posterior", object(), "latent_posterior must be a"),
        ],
    )
    def test_rejects_invalid_input_types(
        self,
        field: str,
        value: object,
        match: str,
    ) -> None:
        """Each input must have its prescribed tensor or posterior type."""
        inputs = {
            "observations": _make_observations(),
            "observation_posterior": _make_observation_posterior(),
            "latent_posterior": _make_latent_posterior(),
        }
        inputs[field] = value

        with pytest.raises(TypeError, match=match):
            update_loading_posterior(**inputs)  # type: ignore[arg-type]

    @pytest.mark.parametrize(
        ("observations", "match"),
        [
            (torch.ones(5), "must have shape"),
            (torch.ones(2, 3, 5), "must have shape"),
            (torch.ones(0, 5), "at least one sample"),
            (torch.ones(3, 4), "same observation_dim"),
        ],
    )
    def test_rejects_incompatible_observation_shape(
        self,
        observations: torch.Tensor,
        match: str,
    ) -> None:
        """Observations must follow the feature-last static shape contract."""
        with pytest.raises(ValueError, match=match):
            update_loading_posterior(
                observations.to(torch.float64),
                _make_observation_posterior(),
                _make_latent_posterior(),
            )

    def test_rejects_mismatched_sample_count(self) -> None:
        """Observations and latent posterior must describe the same samples."""
        with pytest.raises(ValueError, match="same n_samples"):
            update_loading_posterior(
                _make_observations(),
                _make_observation_posterior(),
                _make_latent_posterior(n_samples=2),
            )

    def test_rejects_mismatched_latent_dimension(self) -> None:
        """Observation and latent posteriors must share one latent space."""
        with pytest.raises(ValueError, match="same latent_dim"):
            update_loading_posterior(
                _make_observations(),
                _make_observation_posterior(),
                _make_latent_posterior(latent_dim=3),
            )

    @pytest.mark.parametrize("mismatch", ["observation", "latent"])
    def test_rejects_mismatched_dtype(self, mismatch: str) -> None:
        """All update inputs must share one numerical dtype."""
        observation_dtype = (
            torch.float32 if mismatch == "observation" else torch.float64
        )
        latent_dtype = torch.float32 if mismatch == "latent" else torch.float64

        with pytest.raises(ValueError, match="identical dtypes"):
            update_loading_posterior(
                _make_observations(),
                _make_observation_posterior(dtype=observation_dtype),
                _make_latent_posterior(dtype=latent_dtype),
            )

    @pytest.mark.parametrize("mismatch", ["observation", "latent"])
    def test_rejects_mismatched_device(self, mismatch: str) -> None:
        """All update inputs must reside on one device."""
        observation_device = "meta" if mismatch == "observation" else "cpu"
        latent_device = "meta" if mismatch == "latent" else "cpu"

        with pytest.raises(ValueError, match="same device"):
            update_loading_posterior(
                _make_observations(),
                _make_observation_posterior(device=observation_device),
                _make_latent_posterior(device=latent_device),
            )


class TestUpdateARDPosterior:
    """Tests for the automatic relevance determination coordinate update."""

    def test_matches_independent_groupwise_calculation(self) -> None:
        """Posterior shape and rate agree with direct grouped reductions."""
        loading_posterior = _make_observation_posterior().loading
        observation_prior = _make_observation_prior()

        # Select E[c_dj^2] from each row-wise second-moment matrix, then sum
        # over the 3 and 2 observation rows belonging to the two groups.
        loading_squares = loading_posterior.second_moment.diagonal(
            dim1=-2,
            dim2=-1,
        )
        expected_energy = torch.stack(
            (loading_squares[:3].sum(dim=0), loading_squares[3:].sum(dim=0))
        )
        expected_shape = observation_prior.ard_shape + torch.tensor(
            [[1.5], [1.0]], dtype=torch.float64
        )
        expected_rate = observation_prior.ard_rate + 0.5 * expected_energy

        posterior = update_ard_posterior(loading_posterior, observation_prior)

        assert posterior.shape.shape == (2, 2)
        torch.testing.assert_close(posterior.shape, expected_shape)
        torch.testing.assert_close(posterior.rate, expected_rate)

    def test_rate_includes_loading_uncertainty(self) -> None:
        """Loading covariance contributes in addition to squared means."""
        loading_posterior = _make_observation_posterior().loading
        observation_prior = _make_observation_prior()
        posterior = update_ard_posterior(loading_posterior, observation_prior)

        squared_mean = loading_posterior.mean.square()
        squared_mean_energy = torch.stack(
            (squared_mean[:3].sum(dim=0), squared_mean[3:].sum(dim=0))
        )
        mean_only_rate = observation_prior.ard_rate + 0.5 * squared_mean_energy

        assert torch.all(posterior.rate > mean_only_rate)

    def test_uses_loading_mask_for_inactive_placeholders(self) -> None:
        """The numerical update follows the loading posterior's structure."""
        loading_mask = torch.tensor([[True, False], [True, True]])
        loading_posterior = _make_observation_posterior(
            loading_mask=loading_mask
        ).loading
        # A mismatched prior mask demonstrates that this low-level update does
        # not compare mask values or use them as its structural authority.
        observation_prior = _make_observation_prior()

        posterior = update_ard_posterior(loading_posterior, observation_prior)

        assert torch.all(posterior.shape[~loading_mask] == 1)
        assert torch.all(posterior.rate[~loading_mask] == 1)
        assert torch.all(posterior.shape[loading_mask] != 1)
        assert torch.all(posterior.rate[loading_mask] != 1)

    def test_inactive_inputs_have_zero_gradients(self) -> None:
        """Inactive ARD statistics have no source-parameter gradient paths."""
        group_layout = GroupLayout((3, 2))
        loading_mask = torch.tensor([[True, False], [True, True]])
        loading_mean = torch.tensor(
            [
                [0.8, -0.2],
                [0.1, 0.5],
                [-0.4, 0.3],
                [0.6, 0.2],
                [-0.1, 0.7],
            ],
            dtype=torch.float64,
            requires_grad=True,
        )
        covariance_factor = torch.eye(2, dtype=torch.float64).expand(5, 2, 2).clone()
        covariance_factor.requires_grad_()
        loading_posterior = GaussianLoadingPosterior(
            group_layout=group_layout,
            mean=loading_mean,
            covariance_factor=covariance_factor,
            loading_mask=loading_mask,
        )
        ard_shape = torch.full((2, 2), 1.5, dtype=torch.float64, requires_grad=True)
        ard_rate = torch.full((2, 2), 0.75, dtype=torch.float64, requires_grad=True)
        reference = _make_observation_prior()
        observation_prior = BayesianGaussianObservationPrior(
            group_layout=group_layout,
            ard_shape=ard_shape,
            ard_rate=ard_rate,
            offset_precision=reference.offset_precision,
            noise_precision_shape=reference.noise_precision_shape,
            noise_precision_rate=reference.noise_precision_rate,
            loading_mask=reference.loading_mask,
        )

        posterior = update_ard_posterior(loading_posterior, observation_prior)
        gradients = torch.autograd.grad(
            posterior.shape.sum() + posterior.rate.sum(),
            (loading_mean, covariance_factor, ard_shape, ard_rate),
        )
        observation_mask = loading_posterior.observation_loading_mask
        factor_mask = observation_mask.unsqueeze(-1) & observation_mask.unsqueeze(-2)

        assert torch.count_nonzero(gradients[0][~observation_mask]) == 0
        assert torch.count_nonzero(gradients[1][~factor_mask]) == 0
        assert torch.count_nonzero(gradients[2][~loading_mask]) == 0
        assert torch.count_nonzero(gradients[3][~loading_mask]) == 0

    @pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
    def test_preserves_dtype_and_device(self, dtype: torch.dtype) -> None:
        """The update preserves the shared input dtype and device."""
        posterior = update_ard_posterior(
            _make_observation_posterior(dtype=dtype).loading,
            _make_observation_prior(dtype=dtype),
        )

        assert posterior.shape.dtype == dtype
        assert posterior.rate.dtype == dtype
        assert posterior.shape.device.type == "cpu"
        assert posterior.rate.device.type == "cpu"

    def test_does_not_mutate_inputs(self) -> None:
        """The functional update leaves every source tensor unchanged."""
        loading_posterior = _make_observation_posterior().loading
        observation_prior = _make_observation_prior()
        source_tensors = (
            loading_posterior.mean,
            loading_posterior.covariance_factor,
            observation_prior.ard_shape,
            observation_prior.ard_rate,
        )
        original_values = tuple(tensor.clone() for tensor in source_tensors)

        update_ard_posterior(loading_posterior, observation_prior)

        for tensor, original in zip(source_tensors, original_values, strict=True):
            torch.testing.assert_close(tensor, original)

    def test_passes_autograd_gradcheck(self) -> None:
        """ARD posterior parameters have correct local derivatives."""
        loading_posterior = _make_observation_posterior().loading
        observation_prior = _make_observation_prior()
        inputs = (
            loading_posterior.mean.detach().requires_grad_(),
            loading_posterior.covariance_factor.detach().requires_grad_(),
            observation_prior.ard_shape.detach().requires_grad_(),
            observation_prior.ard_rate.detach().requires_grad_(),
        )

        assert torch.autograd.gradcheck(_ard_update_for_gradcheck, inputs)


class TestUpdateARDPosteriorValidation:
    """Tests for ARD-update input validation."""

    @pytest.mark.parametrize(
        ("field", "value", "match"),
        [
            ("loading_posterior", object(), "loading_posterior must be a"),
            ("observation_prior", object(), "observation_prior must be a"),
        ],
    )
    def test_rejects_invalid_input_types(
        self,
        field: str,
        value: object,
        match: str,
    ) -> None:
        """Both inputs must have their prescribed probabilistic types."""
        inputs = {
            "loading_posterior": _make_observation_posterior().loading,
            "observation_prior": _make_observation_prior(),
        }
        inputs[field] = value

        with pytest.raises(TypeError, match=match):
            update_ard_posterior(**inputs)  # type: ignore[arg-type]

    def test_rejects_mismatched_layout(self) -> None:
        """The posterior and prior must describe the same groups."""
        with pytest.raises(ValueError, match="identical layouts"):
            update_ard_posterior(
                _make_observation_posterior().loading,
                _make_observation_prior(group_layout=GroupLayout((2, 3))),
            )

    def test_rejects_mismatched_latent_dimension(self) -> None:
        """The posterior and prior must describe the same latent space."""
        with pytest.raises(ValueError, match="same latent_dim"):
            update_ard_posterior(
                _make_observation_posterior().loading,
                _make_observation_prior(latent_dim=3),
            )

    def test_rejects_mismatched_dtype(self) -> None:
        """The posterior and prior must share one numerical dtype."""
        with pytest.raises(ValueError, match="identical dtypes"):
            update_ard_posterior(
                _make_observation_posterior(dtype=torch.float32).loading,
                _make_observation_prior(dtype=torch.float64),
            )

    def test_rejects_mismatched_device(self) -> None:
        """The posterior and prior must reside on one device."""
        with pytest.raises(ValueError, match="same device"):
            update_ard_posterior(
                _make_observation_posterior(device="meta").loading,
                _make_observation_prior(),
            )


class TestUpdateOffsetPosterior:
    """Tests for the Gaussian observation-offset coordinate update."""

    def test_matches_independent_dimensionwise_calculation(self) -> None:
        """Posterior statistics agree with scalar conjugate updates."""
        observations = _make_observations()
        observation_posterior = _make_observation_posterior()
        latent_posterior = _make_latent_posterior()
        observation_prior = _make_observation_prior()
        noise_precision = observation_posterior.noise_precision.mean

        expected_mean = observations.new_empty(observation_posterior.observation_dim)
        expected_std = observations.new_empty(observation_posterior.observation_dim)
        for observation_index in range(observation_posterior.observation_dim):
            residual_sum = observations.new_zeros(())
            for sample_index in range(observations.shape[0]):
                reconstruction = torch.dot(
                    observation_posterior.loading.mean[observation_index],
                    latent_posterior.mean[sample_index],
                )
                residual_sum = (
                    residual_sum
                    + observations[sample_index, observation_index]
                    - reconstruction
                )
            variance = (
                observation_prior.offset_precision[observation_index]
                + observations.shape[0] * noise_precision[observation_index]
            ).reciprocal()
            expected_mean[observation_index] = (
                variance * noise_precision[observation_index] * residual_sum
            )
            expected_std[observation_index] = variance.sqrt()

        posterior = update_offset_posterior(
            observations,
            observation_posterior,
            latent_posterior,
            observation_prior,
        )

        assert posterior.mean.shape == (5,)
        torch.testing.assert_close(posterior.mean, expected_mean)
        torch.testing.assert_close(posterior.std, expected_std)

    def test_does_not_pool_observation_dimensions_within_groups(self) -> None:
        """Each offset depends only on its corresponding observation column."""
        observations = _make_observations()
        changed_observations = observations.clone()
        changed_observations[:, 1] += 2.0
        observation_posterior = _make_observation_posterior()
        latent_posterior = _make_latent_posterior()
        observation_prior = _make_observation_prior()

        original = update_offset_posterior(
            observations,
            observation_posterior,
            latent_posterior,
            observation_prior,
        )
        changed = update_offset_posterior(
            changed_observations,
            observation_posterior,
            latent_posterior,
            observation_prior,
        )

        unaffected = torch.tensor([True, False, True, True, True])
        torch.testing.assert_close(changed.mean[unaffected], original.mean[unaffected])
        assert changed.mean[1] != original.mean[1]
        torch.testing.assert_close(changed.std, original.std)

    @pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
    def test_preserves_dtype_and_device(self, dtype: torch.dtype) -> None:
        """The update preserves the shared input dtype and device."""
        posterior = update_offset_posterior(
            _make_observations(dtype=dtype),
            _make_observation_posterior(dtype=dtype),
            _make_latent_posterior(dtype=dtype),
            _make_observation_prior(dtype=dtype),
        )

        assert posterior.mean.dtype == dtype
        assert posterior.std.dtype == dtype
        assert posterior.mean.device.type == "cpu"
        assert posterior.std.device.type == "cpu"

    def test_does_not_mutate_inputs(self) -> None:
        """The functional update leaves every source tensor unchanged."""
        observations = _make_observations()
        observation_posterior = _make_observation_posterior()
        latent_posterior = _make_latent_posterior()
        observation_prior = _make_observation_prior()
        source_tensors = (
            observations,
            observation_posterior.loading.mean,
            observation_posterior.noise_precision.shape,
            observation_posterior.noise_precision.rate,
            latent_posterior.mean,
            observation_prior.offset_precision,
        )
        original_values = tuple(tensor.clone() for tensor in source_tensors)

        update_offset_posterior(
            observations,
            observation_posterior,
            latent_posterior,
            observation_prior,
        )

        for tensor, original in zip(source_tensors, original_values, strict=True):
            torch.testing.assert_close(tensor, original)

    def test_passes_autograd_gradcheck(self) -> None:
        """Offset posterior parameters have correct local derivatives."""
        observation_posterior = _make_observation_posterior()
        latent_posterior = _make_latent_posterior()
        observation_prior = _make_observation_prior()
        inputs = (
            _make_observations().requires_grad_(),
            observation_posterior.loading.mean.detach().requires_grad_(),
            latent_posterior.mean.detach().requires_grad_(),
            observation_posterior.noise_precision.shape.detach().requires_grad_(),
            observation_posterior.noise_precision.rate.detach().requires_grad_(),
            observation_prior.offset_precision.detach().requires_grad_(),
        )

        assert torch.autograd.gradcheck(_offset_update_for_gradcheck, inputs)


class TestUpdateOffsetPosteriorValidation:
    """Tests for observation-offset-update input validation."""

    @pytest.mark.parametrize(
        ("field", "value", "match"),
        [
            ("observations", object(), "observations must be a torch.Tensor"),
            ("observation_posterior", object(), "observation_posterior must be a"),
            ("latent_posterior", object(), "latent_posterior must be a"),
            ("observation_prior", object(), "observation_prior must be a"),
        ],
    )
    def test_rejects_invalid_input_types(
        self,
        field: str,
        value: object,
        match: str,
    ) -> None:
        """Every input must have its prescribed type."""
        inputs = {
            "observations": _make_observations(),
            "observation_posterior": _make_observation_posterior(),
            "latent_posterior": _make_latent_posterior(),
            "observation_prior": _make_observation_prior(),
        }
        inputs[field] = value

        with pytest.raises(TypeError, match=match):
            update_offset_posterior(**inputs)  # type: ignore[arg-type]

    def test_rejects_non_floating_observations(self) -> None:
        """Observation tensors must have a floating-point dtype."""
        with pytest.raises(TypeError, match="floating-point tensor"):
            update_offset_posterior(
                _make_observations().to(torch.int64),
                _make_observation_posterior(),
                _make_latent_posterior(),
                _make_observation_prior(),
            )

    @pytest.mark.parametrize(
        "observations",
        [torch.ones(5), torch.ones(2, 3, 5)],
    )
    def test_rejects_non_matrix_observations(
        self,
        observations: torch.Tensor,
    ) -> None:
        """Observations must be a feature-last matrix."""
        with pytest.raises(ValueError, match="n_samples, observation_dim"):
            update_offset_posterior(
                observations,
                _make_observation_posterior(dtype=observations.dtype),
                _make_latent_posterior(dtype=observations.dtype),
                _make_observation_prior(dtype=observations.dtype),
            )

    def test_rejects_empty_observations(self) -> None:
        """At least one observation sample is required."""
        with pytest.raises(ValueError, match="at least one sample"):
            update_offset_posterior(
                torch.empty(0, 5),
                _make_observation_posterior(dtype=torch.float32),
                _make_latent_posterior(dtype=torch.float32),
                _make_observation_prior(dtype=torch.float32),
            )

    def test_rejects_mismatched_observation_dimension(self) -> None:
        """Data and observation parameters must share their feature dimension."""
        with pytest.raises(ValueError, match="same observation_dim"):
            update_offset_posterior(
                torch.ones(3, 4),
                _make_observation_posterior(dtype=torch.float32),
                _make_latent_posterior(dtype=torch.float32),
                _make_observation_prior(dtype=torch.float32),
            )

    def test_rejects_mismatched_sample_count(self) -> None:
        """Data and latent posterior must contain the same number of samples."""
        with pytest.raises(ValueError, match="same n_samples"):
            update_offset_posterior(
                _make_observations(),
                _make_observation_posterior(),
                _make_latent_posterior(n_samples=4),
                _make_observation_prior(),
            )

    def test_rejects_mismatched_latent_dimension(self) -> None:
        """Observation, latent, and prior objects must share a latent space."""
        with pytest.raises(ValueError, match="same latent_dim"):
            update_offset_posterior(
                _make_observations(),
                _make_observation_posterior(),
                _make_latent_posterior(latent_dim=3),
                _make_observation_prior(),
            )

        with pytest.raises(ValueError, match="same latent_dim"):
            update_offset_posterior(
                _make_observations(),
                _make_observation_posterior(),
                _make_latent_posterior(),
                _make_observation_prior(latent_dim=3),
            )

    def test_rejects_mismatched_layout(self) -> None:
        """Observation posterior and prior must describe the same groups."""
        with pytest.raises(ValueError, match="identical layouts"):
            update_offset_posterior(
                _make_observations(),
                _make_observation_posterior(),
                _make_latent_posterior(),
                _make_observation_prior(group_layout=GroupLayout((2, 3))),
            )

    @pytest.mark.parametrize(
        "field",
        ["observations", "latent_posterior", "observation_prior"],
    )
    def test_rejects_mismatched_dtype(self, field: str) -> None:
        """All numerical inputs must share one dtype."""
        inputs = {
            "observations": _make_observations(),
            "observation_posterior": _make_observation_posterior(),
            "latent_posterior": _make_latent_posterior(),
            "observation_prior": _make_observation_prior(),
        }
        factories = {
            "observations": lambda: _make_observations(dtype=torch.float32),
            "latent_posterior": lambda: _make_latent_posterior(dtype=torch.float32),
            "observation_prior": lambda: _make_observation_prior(dtype=torch.float32),
        }
        inputs[field] = factories[field]()

        with pytest.raises(ValueError, match="identical dtypes"):
            update_offset_posterior(**inputs)  # type: ignore[arg-type]

    @pytest.mark.parametrize(
        "field",
        ["observations", "latent_posterior", "observation_prior"],
    )
    def test_rejects_mismatched_device(self, field: str) -> None:
        """All numerical inputs must reside on one device."""
        inputs = {
            "observations": _make_observations(),
            "observation_posterior": _make_observation_posterior(),
            "latent_posterior": _make_latent_posterior(),
            "observation_prior": _make_observation_prior(),
        }
        factories = {
            "observations": lambda: _make_observations(device="meta"),
            "latent_posterior": lambda: _make_latent_posterior(device="meta"),
            "observation_prior": lambda: _make_observation_prior(device="meta"),
        }
        inputs[field] = factories[field]()

        with pytest.raises(ValueError, match="same device"):
            update_offset_posterior(**inputs)  # type: ignore[arg-type]


class TestUpdateNoisePrecisionPosterior:
    """Tests for the observation-noise precision coordinate update."""

    def test_matches_independent_scalar_calculation(self) -> None:
        """Gamma parameters agree with direct scalar moment calculations."""
        observations = _make_observations()
        observation_posterior = _make_observation_posterior()
        latent_posterior = _make_latent_posterior()
        observation_prior = _make_observation_prior()
        variational_state = GFAVariationalState(
            observation_posterior=observation_posterior,
            latent_posterior=latent_posterior,
        )
        expected_error = _reference_reconstruction_error(
            observations,
            variational_state,
        )

        # The conjugate Gamma update adds half the expected residual energy for
        # each observed dimension to its prior rate.
        expected_shape = (
            observation_prior.noise_precision_shape + 0.5 * observations.shape[0]
        )
        expected_rate = observation_prior.noise_precision_rate + 0.5 * expected_error

        posterior = update_noise_precision_posterior(
            observations,
            observation_posterior,
            latent_posterior,
            observation_prior,
        )

        assert posterior.shape.shape == (5,)
        torch.testing.assert_close(posterior.shape, expected_shape)
        torch.testing.assert_close(posterior.rate, expected_rate)

    def test_rate_includes_all_posterior_uncertainties(self) -> None:
        """Offset, loading, and latent uncertainty all increase the rate."""
        observations = _make_observations()
        observation_posterior = _make_observation_posterior()
        latent_posterior = _make_latent_posterior()
        observation_prior = _make_observation_prior()
        loading = observation_posterior.loading
        offset = observation_posterior.offset

        mean_reconstruction = latent_posterior.mean @ loading.mean.mT
        mean_only_error = (
            (observations - offset.mean - mean_reconstruction).square().sum(dim=0)
        )
        offset_uncertainty = latent_posterior.n_samples * offset.variance
        latent_covariance = (
            latent_posterior.covariance_cholesky
            @ latent_posterior.covariance_cholesky.mT
        )
        latent_uncertainty = latent_posterior.n_samples * torch.einsum(
            "dij,ij->d",
            loading.second_moment,
            latent_covariance,
        )
        latent_mean_outer_sum = latent_posterior.mean.mT @ latent_posterior.mean
        loading_uncertainty = torch.einsum(
            "dij,ij->d",
            loading.covariance,
            latent_mean_outer_sum,
        )

        posterior = update_noise_precision_posterior(
            observations,
            observation_posterior,
            latent_posterior,
            observation_prior,
        )

        assert torch.all(offset_uncertainty > 0)
        assert torch.all(latent_uncertainty > 0)
        assert torch.all(loading_uncertainty > 0)
        expected_rate = observation_prior.noise_precision_rate + 0.5 * (
            mean_only_error
            + offset_uncertainty
            + latent_uncertainty
            + loading_uncertainty
        )
        torch.testing.assert_close(posterior.rate, expected_rate)

    @pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
    def test_preserves_dtype_and_device(self, dtype: torch.dtype) -> None:
        """The update preserves the shared input dtype and device."""
        posterior = update_noise_precision_posterior(
            _make_observations(dtype=dtype),
            _make_observation_posterior(dtype=dtype),
            _make_latent_posterior(dtype=dtype),
            _make_observation_prior(dtype=dtype),
        )

        assert posterior.shape.dtype == dtype
        assert posterior.rate.dtype == dtype
        assert posterior.shape.device.type == "cpu"
        assert posterior.rate.device.type == "cpu"

    def test_does_not_mutate_inputs(self) -> None:
        """The functional update leaves every source tensor unchanged."""
        observations = _make_observations()
        observation_posterior = _make_observation_posterior()
        latent_posterior = _make_latent_posterior()
        observation_prior = _make_observation_prior()
        source_tensors = (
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
        original_values = tuple(tensor.clone() for tensor in source_tensors)

        update_noise_precision_posterior(
            observations,
            observation_posterior,
            latent_posterior,
            observation_prior,
        )

        for tensor, original in zip(source_tensors, original_values, strict=True):
            torch.testing.assert_close(tensor, original)

    def test_passes_autograd_gradcheck(self) -> None:
        """Noise posterior parameters have correct local derivatives."""
        observation_posterior = _make_observation_posterior()
        latent_posterior = _make_latent_posterior()
        observation_prior = _make_observation_prior()
        inputs = (
            _make_observations().requires_grad_(),
            observation_posterior.loading.mean.detach().requires_grad_(),
            observation_posterior.loading.covariance_factor.detach().requires_grad_(),
            observation_posterior.offset.mean.detach().requires_grad_(),
            observation_posterior.offset.std.detach().requires_grad_(),
            latent_posterior.mean.detach().requires_grad_(),
            latent_posterior.covariance_cholesky.detach().requires_grad_(),
            observation_prior.noise_precision_shape.detach().requires_grad_(),
            observation_prior.noise_precision_rate.detach().requires_grad_(),
        )

        assert torch.autograd.gradcheck(
            _noise_precision_update_for_gradcheck,
            inputs,
        )


class TestUpdateNoisePrecisionPosteriorValidation:
    """Tests for observation-noise-update input validation."""

    @pytest.mark.parametrize(
        ("field", "value", "match"),
        [
            ("observations", object(), "observations must be a torch.Tensor"),
            ("observation_posterior", object(), "observation_posterior must be a"),
            ("latent_posterior", object(), "latent_posterior must be a"),
            ("observation_prior", object(), "observation_prior must be a"),
        ],
    )
    def test_rejects_invalid_input_types(
        self,
        field: str,
        value: object,
        match: str,
    ) -> None:
        """Every input must have its prescribed type."""
        inputs = {
            "observations": _make_observations(),
            "observation_posterior": _make_observation_posterior(),
            "latent_posterior": _make_latent_posterior(),
            "observation_prior": _make_observation_prior(),
        }
        inputs[field] = value

        with pytest.raises(TypeError, match=match):
            update_noise_precision_posterior(**inputs)  # type: ignore[arg-type]

    def test_rejects_non_floating_observations(self) -> None:
        """Observation tensors must have a floating-point dtype."""
        with pytest.raises(TypeError, match="floating-point tensor"):
            update_noise_precision_posterior(
                _make_observations().to(torch.int64),
                _make_observation_posterior(),
                _make_latent_posterior(),
                _make_observation_prior(),
            )

    @pytest.mark.parametrize(
        "observations",
        [torch.ones(5), torch.ones(2, 3, 5)],
    )
    def test_rejects_non_matrix_observations(
        self,
        observations: torch.Tensor,
    ) -> None:
        """Observations must be a feature-last matrix."""
        with pytest.raises(ValueError, match="n_samples, observation_dim"):
            update_noise_precision_posterior(
                observations,
                _make_observation_posterior(dtype=observations.dtype),
                _make_latent_posterior(dtype=observations.dtype),
                _make_observation_prior(dtype=observations.dtype),
            )

    def test_rejects_empty_observations(self) -> None:
        """At least one observation sample is required."""
        with pytest.raises(ValueError, match="at least one sample"):
            update_noise_precision_posterior(
                torch.empty(0, 5),
                _make_observation_posterior(dtype=torch.float32),
                _make_latent_posterior(dtype=torch.float32),
                _make_observation_prior(dtype=torch.float32),
            )

    def test_rejects_mismatched_observation_dimension(self) -> None:
        """Data and observation parameters must share their feature dimension."""
        with pytest.raises(ValueError, match="same observation_dim"):
            update_noise_precision_posterior(
                torch.ones(3, 4),
                _make_observation_posterior(dtype=torch.float32),
                _make_latent_posterior(dtype=torch.float32),
                _make_observation_prior(dtype=torch.float32),
            )

    def test_rejects_mismatched_sample_count(self) -> None:
        """Data and latent posterior must contain the same number of samples."""
        with pytest.raises(ValueError, match="same n_samples"):
            update_noise_precision_posterior(
                _make_observations(),
                _make_observation_posterior(),
                _make_latent_posterior(n_samples=4),
                _make_observation_prior(),
            )

    def test_rejects_mismatched_latent_dimension(self) -> None:
        """Observation, latent, and prior objects must share a latent space."""
        with pytest.raises(ValueError, match="same latent_dim"):
            update_noise_precision_posterior(
                _make_observations(),
                _make_observation_posterior(),
                _make_latent_posterior(latent_dim=3),
                _make_observation_prior(),
            )

        with pytest.raises(ValueError, match="same latent_dim"):
            update_noise_precision_posterior(
                _make_observations(),
                _make_observation_posterior(),
                _make_latent_posterior(),
                _make_observation_prior(latent_dim=3),
            )

    def test_rejects_mismatched_layout(self) -> None:
        """Observation posterior and prior must describe the same groups."""
        with pytest.raises(ValueError, match="identical layouts"):
            update_noise_precision_posterior(
                _make_observations(),
                _make_observation_posterior(),
                _make_latent_posterior(),
                _make_observation_prior(group_layout=GroupLayout((2, 3))),
            )

    @pytest.mark.parametrize(
        "field",
        ["observations", "latent_posterior", "observation_prior"],
    )
    def test_rejects_mismatched_dtype(self, field: str) -> None:
        """All numerical inputs must share one dtype."""
        inputs = {
            "observations": _make_observations(),
            "observation_posterior": _make_observation_posterior(),
            "latent_posterior": _make_latent_posterior(),
            "observation_prior": _make_observation_prior(),
        }
        factories = {
            "observations": lambda: _make_observations(dtype=torch.float32),
            "latent_posterior": lambda: _make_latent_posterior(dtype=torch.float32),
            "observation_prior": lambda: _make_observation_prior(dtype=torch.float32),
        }
        inputs[field] = factories[field]()

        with pytest.raises(ValueError, match="identical dtypes"):
            update_noise_precision_posterior(**inputs)  # type: ignore[arg-type]

    @pytest.mark.parametrize(
        "field",
        ["observations", "latent_posterior", "observation_prior"],
    )
    def test_rejects_mismatched_device(self, field: str) -> None:
        """All numerical inputs must reside on one device."""
        inputs = {
            "observations": _make_observations(),
            "observation_posterior": _make_observation_posterior(),
            "latent_posterior": _make_latent_posterior(),
            "observation_prior": _make_observation_prior(),
        }
        factories = {
            "observations": lambda: _make_observations(device="meta"),
            "latent_posterior": lambda: _make_latent_posterior(device="meta"),
            "observation_prior": lambda: _make_observation_prior(device="meta"),
        }
        inputs[field] = factories[field]()

        with pytest.raises(ValueError, match="same device"):
            update_noise_precision_posterior(**inputs)  # type: ignore[arg-type]


class TestApplyMinimumPrivateVariance:
    """Tests for the private-variance constraint."""

    def test_matches_legacy_mean_precision_cap(self) -> None:
        """Adjusted rates reproduce elementwise expected-precision capping."""
        posterior = GammaPosterior(
            shape=torch.tensor([2.0, 3.0, 4.0], dtype=torch.float64),
            rate=torch.tensor([4.0, 3.0, 1.0], dtype=torch.float64),
        )
        minimum_private_variance = torch.tensor(
            [1.0, 1.5, 0.5],
            dtype=torch.float64,
        )

        bounded = _apply_minimum_private_variance(
            posterior,
            minimum_private_variance,
        )

        expected_mean_precision = torch.minimum(
            posterior.mean,
            minimum_private_variance.reciprocal(),
        )
        torch.testing.assert_close(bounded.mean, expected_mean_precision)
        torch.testing.assert_close(
            bounded.rate,
            torch.tensor([4.0, 4.5, 2.0], dtype=torch.float64),
        )

    def test_gradients_follow_active_constraint_branches(self) -> None:
        """Only each selected rate branch receives its corresponding gradient."""
        shape = torch.tensor(
            [2.0, 3.0, 4.0],
            dtype=torch.float64,
            requires_grad=True,
        )
        rate = torch.tensor(
            [4.0, 3.0, 1.0],
            dtype=torch.float64,
            requires_grad=True,
        )
        minimum_private_variance = torch.tensor(
            [1.0, 1.5, 0.5],
            dtype=torch.float64,
            requires_grad=True,
        )

        bounded = _apply_minimum_private_variance(
            GammaPosterior(shape=shape, rate=rate),
            minimum_private_variance,
        )
        gradients = torch.autograd.grad(
            bounded.rate.sum(),
            (shape, rate, minimum_private_variance),
        )

        # The first entry is unconstrained and preserves its original rate.
        # The other entries use shape * minimum_private_variance.
        torch.testing.assert_close(
            gradients[0],
            torch.tensor([0.0, 1.5, 0.5], dtype=torch.float64),
        )
        torch.testing.assert_close(
            gradients[1],
            torch.tensor([1.0, 0.0, 0.0], dtype=torch.float64),
        )
        torch.testing.assert_close(
            gradients[2],
            torch.tensor([0.0, 3.0, 4.0], dtype=torch.float64),
        )

    def test_passes_autograd_gradcheck(self) -> None:
        """The piecewise update has correct derivatives away from its boundary."""
        inputs = (
            torch.tensor([2.0, 3.0, 4.0], dtype=torch.float64, requires_grad=True),
            torch.tensor([4.0, 3.0, 1.0], dtype=torch.float64, requires_grad=True),
            torch.tensor([1.0, 1.5, 0.5], dtype=torch.float64, requires_grad=True),
        )

        assert torch.autograd.gradcheck(
            _minimum_private_variance_for_gradcheck,
            inputs,
        )

    @pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
    def test_preserves_dtype_and_device(self, dtype: torch.dtype) -> None:
        """The constraint preserves the shared input dtype and device."""
        posterior = GammaPosterior(
            shape=torch.tensor([2.0, 3.0], dtype=dtype),
            rate=torch.tensor([4.0, 1.0], dtype=dtype),
        )
        bounded = _apply_minimum_private_variance(
            posterior,
            torch.tensor([1.0, 0.5], dtype=dtype),
        )

        assert bounded.shape.dtype == dtype
        assert bounded.rate.dtype == dtype
        assert bounded.shape.device.type == "cpu"
        assert bounded.rate.device.type == "cpu"

    def test_does_not_mutate_inputs(self) -> None:
        """The constraint leaves the source posterior and bound unchanged."""
        posterior = GammaPosterior(
            shape=torch.tensor([2.0, 3.0], dtype=torch.float64),
            rate=torch.tensor([4.0, 1.0], dtype=torch.float64),
        )
        minimum_private_variance = torch.tensor([1.0, 0.5], dtype=torch.float64)
        original_shape = posterior.shape.clone()
        original_rate = posterior.rate.clone()
        original_bound = minimum_private_variance.clone()

        _apply_minimum_private_variance(posterior, minimum_private_variance)

        torch.testing.assert_close(posterior.shape, original_shape)
        torch.testing.assert_close(posterior.rate, original_rate)
        torch.testing.assert_close(minimum_private_variance, original_bound)


class TestApplyMinimumPrivateVarianceValidation:
    """Tests for private-variance-constraint input validation."""

    def test_rejects_invalid_posterior_type(self) -> None:
        """The noise posterior must use the shared Gamma representation."""
        with pytest.raises(TypeError, match="must be a GammaPosterior"):
            _apply_minimum_private_variance(
                object(),  # type: ignore[arg-type]
                torch.ones(2),
            )

    def test_rejects_nonvector_posterior(self) -> None:
        """The noise posterior must have one entry per observed dimension."""
        posterior = GammaPosterior(shape=torch.ones(2, 2), rate=torch.ones(2, 2))

        with pytest.raises(ValueError, match=r"shape \(observation_dim,\)"):
            _apply_minimum_private_variance(posterior, torch.ones(2, 2))

    @pytest.mark.parametrize(
        "minimum_private_variance",
        [object(), torch.ones(2, dtype=torch.int64)],
    )
    def test_rejects_invalid_bound_type(
        self,
        minimum_private_variance: object,
    ) -> None:
        """The lower bound must be a floating-point tensor."""
        posterior = GammaPosterior(shape=torch.ones(2), rate=torch.ones(2))

        with pytest.raises(TypeError, match="minimum_private_variance must be a"):
            _apply_minimum_private_variance(
                posterior,
                minimum_private_variance,  # type: ignore[arg-type]
            )

    def test_rejects_mismatched_shape(self) -> None:
        """The posterior and lower bound must have identical shapes."""
        posterior = GammaPosterior(shape=torch.ones(2), rate=torch.ones(2))

        with pytest.raises(ValueError, match="identical shapes"):
            _apply_minimum_private_variance(posterior, torch.ones(3))

    def test_rejects_mismatched_dtype(self) -> None:
        """The posterior and lower bound must have identical dtypes."""
        posterior = GammaPosterior(
            shape=torch.ones(2, dtype=torch.float64),
            rate=torch.ones(2, dtype=torch.float64),
        )

        with pytest.raises(ValueError, match="identical dtypes"):
            _apply_minimum_private_variance(
                posterior,
                torch.ones(2, dtype=torch.float32),
            )

    def test_rejects_mismatched_device(self) -> None:
        """The posterior and lower bound must reside on one device."""
        posterior = GammaPosterior(
            shape=torch.ones(2, device="meta"),
            rate=torch.ones(2, device="meta"),
        )

        with pytest.raises(ValueError, match="same device"):
            _apply_minimum_private_variance(posterior, torch.ones(2))


class TestGFACAVIStep:
    """Tests for one complete group factor analysis update cycle."""

    def test_matches_explicit_coordinate_order(self) -> None:
        """The composed cycle matches its ordered component updates."""
        observations = _make_observations()
        variational_state = _make_variational_state()
        observation_prior = _make_observation_prior()
        observation_posterior = variational_state.observation_posterior
        latent_posterior = variational_state.latent_posterior

        offset_posterior = update_offset_posterior(
            observations,
            observation_posterior,
            latent_posterior,
            observation_prior,
        )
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
        observation_posterior = replace(
            observation_posterior,
            noise_precision=noise_precision_posterior,
        )
        latent_posterior = infer_latent_posterior(
            observations,
            observation_posterior,
        )
        expected_variational_state = GFAVariationalState(
            observation_posterior=observation_posterior,
            latent_posterior=latent_posterior,
        )

        actual_variational_state = gfa_cavi_step(
            observations,
            variational_state,
            observation_prior,
        )

        _assert_variational_states_close(
            actual_variational_state,
            expected_variational_state,
        )

    def test_applies_private_variance_bound_before_latent_update(self) -> None:
        """The latent update consumes the bounded noise posterior."""
        observations = _make_observations()
        variational_state = _make_variational_state()
        observation_prior = _make_observation_prior()
        unconstrained_variational_state = gfa_cavi_step(
            observations,
            variational_state,
            observation_prior,
        )
        unconstrained_noise = (
            unconstrained_variational_state.observation_posterior.noise_precision
        )
        minimum_private_variance = (
            2 * unconstrained_noise.rate / unconstrained_noise.shape
        )
        expected_noise_posterior = _apply_minimum_private_variance(
            unconstrained_noise,
            minimum_private_variance,
        )
        expected_observation_posterior = replace(
            unconstrained_variational_state.observation_posterior,
            noise_precision=expected_noise_posterior,
        )
        expected_latent_posterior = infer_latent_posterior(
            observations,
            expected_observation_posterior,
        )

        constrained_variational_state = gfa_cavi_step(
            observations,
            variational_state,
            observation_prior,
            minimum_private_variance=minimum_private_variance,
        )

        torch.testing.assert_close(
            constrained_variational_state.observation_posterior.noise_precision.rate,
            expected_noise_posterior.rate,
        )
        torch.testing.assert_close(
            constrained_variational_state.latent_posterior.mean,
            expected_latent_posterior.mean,
        )
        torch.testing.assert_close(
            constrained_variational_state.latent_posterior.covariance_cholesky,
            expected_latent_posterior.covariance_cholesky,
        )
        assert not torch.allclose(
            constrained_variational_state.latent_posterior.mean,
            unconstrained_variational_state.latent_posterior.mean,
        )

    def test_preserves_loading_mask(self) -> None:
        """The cycle retains exact structural loading inactivity."""
        loading_mask = torch.tensor([[True, False], [True, True]])
        variational_state = _make_variational_state(loading_mask=loading_mask)
        observation_prior = _make_observation_prior(loading_mask=loading_mask)

        updated_variational_state = gfa_cavi_step(
            _make_observations(),
            variational_state,
            observation_prior,
        )

        loading_posterior = updated_variational_state.observation_posterior.loading
        observation_mask = loading_posterior.observation_loading_mask
        # Apply each row's latent mask to both axes of its covariance factor:
        # (observation_dim, latent_dim) ->
        # (observation_dim, latent_dim, latent_dim)
        factor_mask = observation_mask.unsqueeze(-1) & observation_mask.unsqueeze(-2)
        assert torch.equal(loading_posterior.loading_mask, loading_mask)
        assert torch.count_nonzero(loading_posterior.mean[~observation_mask]) == 0
        assert (
            torch.count_nonzero(loading_posterior.covariance_factor[~factor_mask]) == 0
        )

    @pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
    def test_preserves_dtype_and_device(self, dtype: torch.dtype) -> None:
        """The cycle preserves the shared input dtype and device."""
        updated_variational_state = gfa_cavi_step(
            _make_observations(dtype=dtype),
            _make_variational_state(dtype=dtype),
            _make_observation_prior(dtype=dtype),
        )

        observation_posterior = updated_variational_state.observation_posterior
        result_tensors = (
            observation_posterior.loading.mean,
            observation_posterior.loading.covariance_factor,
            observation_posterior.ard.shape,
            observation_posterior.ard.rate,
            observation_posterior.offset.mean,
            observation_posterior.offset.std,
            observation_posterior.noise_precision.shape,
            observation_posterior.noise_precision.rate,
            updated_variational_state.latent_posterior.mean,
            updated_variational_state.latent_posterior.covariance_cholesky,
        )
        for tensor in result_tensors:
            assert tensor.dtype == dtype
            assert tensor.device.type == "cpu"

    def test_does_not_mutate_inputs(self) -> None:
        """The cycle leaves the incoming variational state and inputs unchanged."""
        observations = _make_observations()
        variational_state = _make_variational_state()
        observation_prior = _make_observation_prior()
        observation_posterior = variational_state.observation_posterior
        source_tensors = (
            observations,
            observation_posterior.loading.mean,
            observation_posterior.loading.covariance_factor,
            observation_posterior.loading.loading_mask,
            observation_posterior.ard.shape,
            observation_posterior.ard.rate,
            observation_posterior.offset.mean,
            observation_posterior.offset.std,
            observation_posterior.noise_precision.shape,
            observation_posterior.noise_precision.rate,
            variational_state.latent_posterior.mean,
            variational_state.latent_posterior.covariance_cholesky,
            observation_prior.ard_shape,
            observation_prior.ard_rate,
            observation_prior.offset_precision,
            observation_prior.noise_precision_shape,
            observation_prior.noise_precision_rate,
            observation_prior.loading_mask,
        )
        original_values = tuple(tensor.clone() for tensor in source_tensors)

        updated_variational_state = gfa_cavi_step(
            observations,
            variational_state,
            observation_prior,
        )

        assert updated_variational_state is not variational_state
        for tensor, original in zip(source_tensors, original_values, strict=True):
            torch.testing.assert_close(tensor, original)

    def test_passes_autograd_gradcheck(self) -> None:
        """The complete cycle preserves observation-to-posterior gradients."""
        observations = _make_observations().requires_grad_()

        assert torch.autograd.gradcheck(
            _gfa_cavi_step_for_gradcheck,
            (observations,),
        )


class TestGFACAVIStepValidation:
    """Tests for complete-cycle input validation."""

    @pytest.mark.parametrize(
        ("field", "value", "match"),
        [
            (
                "variational_state",
                object(),
                "variational_state must be a GFAVariationalState",
            ),
            (
                "observation_prior",
                object(),
                "observation_prior must be a BayesianGaussianObservationPrior",
            ),
        ],
    )
    def test_rejects_invalid_composed_input_types(
        self,
        field: str,
        value: object,
        match: str,
    ) -> None:
        """Composed inputs must use their prescribed probabilistic types."""
        inputs = {
            "observations": _make_observations(),
            "variational_state": _make_variational_state(),
            "observation_prior": _make_observation_prior(),
        }
        inputs[field] = value

        with pytest.raises(TypeError, match=match):
            gfa_cavi_step(**inputs)  # type: ignore[arg-type]


class TestGFAELBO:
    """Tests for the group factor analysis evidence lower bound."""

    def test_matches_independent_fully_active_calculation(self) -> None:
        """The bound agrees with PyTorch distribution identities."""
        observations = _make_observations()
        variational_state = _make_variational_state()
        observation_prior = _make_observation_prior()

        actual = gfa_elbo(observations, variational_state, observation_prior)
        expected = _reference_gfa_elbo(
            observations,
            variational_state,
            observation_prior,
        )

        torch.testing.assert_close(actual, expected)

    @pytest.mark.parametrize(
        "loading_mask",
        [
            torch.tensor([[True, False], [True, True]]),
            torch.tensor([[False, True], [True, True]]),
            torch.tensor([[False, False], [True, True]]),
        ],
    )
    def test_mask_matches_independent_active_subspace_calculation(
        self,
        loading_mask: torch.Tensor,
    ) -> None:
        """Inactive loading and ARD coordinates are absent from the bound."""
        observations = _make_observations()
        variational_state = _make_variational_state(loading_mask=loading_mask)
        observation_prior = _make_observation_prior(loading_mask=loading_mask)

        actual = gfa_elbo(observations, variational_state, observation_prior)
        expected = _reference_gfa_elbo(
            observations,
            variational_state,
            observation_prior,
        )

        torch.testing.assert_close(actual, expected)

    def test_recomputes_error_from_current_latent_posterior(self) -> None:
        """The likelihood reflects current latents rather than a stale noise rate."""
        observations = _make_observations()
        variational_state = _make_variational_state()
        negated_latent = replace(
            variational_state.latent_posterior,
            mean=-variational_state.latent_posterior.mean,
        )
        negated_variational_state = replace(
            variational_state,
            latent_posterior=negated_latent,
        )
        observation_prior = _make_observation_prior()

        original = gfa_elbo(observations, variational_state, observation_prior)
        negated = gfa_elbo(
            observations,
            negated_variational_state,
            observation_prior,
        )

        # Negation preserves the latent KL term and leaves the noise posterior
        # unchanged. Only a fresh reconstruction calculation distinguishes the
        # two variational states through their different mean predictions.
        assert not torch.allclose(original, negated)

    def test_inactive_ard_prior_entries_have_zero_gradients(self) -> None:
        """Excluded ARD prior entries have no path into the bound."""
        loading_mask = torch.tensor([[True, False], [True, True]])
        variational_state = _make_variational_state(loading_mask=loading_mask)
        reference_prior = _make_observation_prior(loading_mask=loading_mask)
        ard_shape = reference_prior.ard_shape.detach().requires_grad_()
        # Avoid the stationary point where the fixture's prior and posterior
        # means coincide and the active prior-rate gradient is legitimately zero.
        ard_rate = (1.2 * reference_prior.ard_rate).detach().requires_grad_()
        observation_prior = replace(
            reference_prior,
            ard_shape=ard_shape,
            ard_rate=ard_rate,
        )

        value = gfa_elbo(
            _make_observations(),
            variational_state,
            observation_prior,
        )
        shape_gradient, rate_gradient = torch.autograd.grad(
            value,
            (ard_shape, ard_rate),
        )

        assert torch.count_nonzero(shape_gradient[~loading_mask]) == 0
        assert torch.count_nonzero(rate_gradient[~loading_mask]) == 0
        assert torch.all(torch.isfinite(shape_gradient[loading_mask]))
        assert torch.all(torch.isfinite(rate_gradient[loading_mask]))
        assert torch.all(shape_gradient[loading_mask] != 0)
        assert torch.all(rate_gradient[loading_mask] != 0)

    @pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
    def test_returns_scalar_with_shared_dtype_and_device(
        self,
        dtype: torch.dtype,
    ) -> None:
        """The bound is a scalar on the input tensor's dtype and device."""
        value = gfa_elbo(
            _make_observations(dtype=dtype),
            _make_variational_state(dtype=dtype),
            _make_observation_prior(dtype=dtype),
        )

        assert value.shape == torch.Size([])
        assert value.dtype == dtype
        assert value.device.type == "cpu"

    def test_does_not_mutate_inputs(self) -> None:
        """Evaluation leaves the variational state, prior, and data unchanged."""
        observations = _make_observations()
        variational_state = _make_variational_state()
        observation_prior = _make_observation_prior()
        observation_posterior = variational_state.observation_posterior
        source_tensors = (
            observations,
            observation_posterior.loading.mean,
            observation_posterior.loading.covariance_factor,
            observation_posterior.loading.loading_mask,
            observation_posterior.ard.shape,
            observation_posterior.ard.rate,
            observation_posterior.offset.mean,
            observation_posterior.offset.std,
            observation_posterior.noise_precision.shape,
            observation_posterior.noise_precision.rate,
            variational_state.latent_posterior.mean,
            variational_state.latent_posterior.covariance_cholesky,
            observation_prior.ard_shape,
            observation_prior.ard_rate,
            observation_prior.offset_precision,
            observation_prior.noise_precision_shape,
            observation_prior.noise_precision_rate,
            observation_prior.loading_mask,
        )
        original_values = tuple(tensor.clone() for tensor in source_tensors)

        gfa_elbo(observations, variational_state, observation_prior)

        for tensor, original in zip(source_tensors, original_values, strict=True):
            torch.testing.assert_close(tensor, original)

    def test_passes_autograd_gradcheck(self) -> None:
        """The bound has correct derivatives for all continuous inputs."""
        observations = _make_observations().requires_grad_()
        variational_state = _make_variational_state()
        observation_posterior = variational_state.observation_posterior
        observation_prior = _make_observation_prior()
        inputs = (
            observations,
            observation_posterior.loading.mean.detach().requires_grad_(),
            observation_posterior.loading.covariance_factor.detach().requires_grad_(),
            observation_posterior.ard.shape.detach().requires_grad_(),
            observation_posterior.ard.rate.detach().requires_grad_(),
            observation_posterior.offset.mean.detach().requires_grad_(),
            observation_posterior.offset.std.detach().requires_grad_(),
            observation_posterior.noise_precision.shape.detach().requires_grad_(),
            observation_posterior.noise_precision.rate.detach().requires_grad_(),
            variational_state.latent_posterior.mean.detach().requires_grad_(),
            variational_state.latent_posterior.covariance_cholesky.detach().requires_grad_(),
            observation_prior.ard_shape.detach().requires_grad_(),
            observation_prior.ard_rate.detach().requires_grad_(),
            observation_prior.offset_precision.detach().requires_grad_(),
            observation_prior.noise_precision_shape.detach().requires_grad_(),
            observation_prior.noise_precision_rate.detach().requires_grad_(),
        )

        assert torch.autograd.gradcheck(_gfa_elbo_for_gradcheck, inputs)


class TestGFAELBOValidation:
    """Tests for evidence-lower-bound input validation."""

    @pytest.mark.parametrize(
        ("field", "value", "match"),
        [
            ("observations", object(), "observations must be a torch.Tensor"),
            (
                "observations",
                torch.ones(3, 5, dtype=torch.int64),
                "floating-point tensor",
            ),
            (
                "variational_state",
                object(),
                "variational_state must be a GFAVariationalState",
            ),
            (
                "observation_prior",
                object(),
                "observation_prior must be a BayesianGaussianObservationPrior",
            ),
        ],
    )
    def test_rejects_invalid_input_types(
        self,
        field: str,
        value: object,
        match: str,
    ) -> None:
        """Each input must have its prescribed tensor or probabilistic type."""
        inputs = {
            "observations": _make_observations(),
            "variational_state": _make_variational_state(),
            "observation_prior": _make_observation_prior(),
        }
        inputs[field] = value

        with pytest.raises(TypeError, match=match):
            gfa_elbo(**inputs)  # type: ignore[arg-type]

    @pytest.mark.parametrize(
        ("observations", "match"),
        [
            (torch.ones(5), "must have shape"),
            (torch.ones(2, 3, 5), "must have shape"),
            (torch.ones(0, 5), "at least one sample"),
            (torch.ones(2, 5), "same dimensions"),
            (torch.ones(3, 4), "same dimensions"),
        ],
    )
    def test_rejects_incompatible_observation_shape(
        self,
        observations: torch.Tensor,
        match: str,
    ) -> None:
        """Observations must match the variational state's dimensions."""
        with pytest.raises(ValueError, match=match):
            gfa_elbo(
                observations.to(torch.float64),
                _make_variational_state(),
                _make_observation_prior(),
            )

    def test_rejects_mismatched_layout(self) -> None:
        """The variational state and prior must describe the same groups."""
        with pytest.raises(ValueError, match="identical layouts"):
            gfa_elbo(
                _make_observations(),
                _make_variational_state(),
                _make_observation_prior(group_layout=GroupLayout((2, 3))),
            )

    def test_rejects_mismatched_latent_dimension(self) -> None:
        """The variational state and prior must describe the same latent space."""
        with pytest.raises(ValueError, match="same latent_dim"):
            gfa_elbo(
                _make_observations(),
                _make_variational_state(),
                _make_observation_prior(latent_dim=3),
            )

    @pytest.mark.parametrize("mismatch", ["observations", "observation_prior"])
    def test_rejects_mismatched_dtype(self, mismatch: str) -> None:
        """Data, variational state, and prior must use one floating-point dtype."""
        observation_dtype = (
            torch.float32 if mismatch == "observations" else torch.float64
        )
        prior_dtype = (
            torch.float32 if mismatch == "observation_prior" else torch.float64
        )

        with pytest.raises(ValueError, match="identical dtypes"):
            gfa_elbo(
                _make_observations(dtype=observation_dtype),
                _make_variational_state(),
                _make_observation_prior(dtype=prior_dtype),
            )

    @pytest.mark.parametrize("mismatch", ["observations", "observation_prior"])
    def test_rejects_mismatched_device(self, mismatch: str) -> None:
        """Data, variational state, and prior must reside on one device."""
        observation_device = "meta" if mismatch == "observations" else "cpu"
        prior_device = "meta" if mismatch == "observation_prior" else "cpu"

        with pytest.raises(ValueError, match="same device"):
            gfa_elbo(
                _make_observations(device=observation_device),
                _make_variational_state(),
                _make_observation_prior(device=prior_device),
            )
