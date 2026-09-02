"""Test pure Group Factor Analysis inference updates."""

import pytest
import torch

from latents.data import GroupLayout
from latents.distributions import DiagonalGaussianPosterior, GammaPosterior
from latents.gfa.functional import update_latent_posterior
from latents.observation.gaussian import (
    BayesianGaussianObservationPosterior,
    GaussianLoadingPosterior,
)


def _make_observation_posterior(
    *,
    dtype: torch.dtype = torch.float64,
    device: torch.device | str = "cpu",
    loading_mask: torch.Tensor | None = None,
) -> BayesianGaussianObservationPosterior:
    """Construct a nontrivial observation posterior for update tests."""
    layout = GroupLayout((3, 2))
    latent_dim = 2
    if loading_mask is None:
        loading_mask = torch.ones(
            layout.n_groups,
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
            layout=layout,
            mean=loading_mean,
            # Gradient perturbations must remain within the posterior's
            # lower-triangular covariance-factor parameterization.
            covariance_factor=torch.tril(covariance_factor),
            loading_mask=loading_mask,
        ),
        ard=GammaPosterior(
            shape=torch.full(
                (layout.n_groups, latent_dim), 2.0, dtype=dtype, device=device
            ),
            rate=torch.ones(layout.n_groups, latent_dim, dtype=dtype, device=device),
        ),
        offset=DiagonalGaussianPosterior(
            mean=torch.tensor([0.2, -0.1, 0.3, 0.0, -0.2], dtype=dtype, device=device),
            std=torch.full((layout.dim,), 0.1, dtype=dtype, device=device),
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


def _update_for_gradcheck(
    observations: torch.Tensor,
    loading_mean: torch.Tensor,
    covariance_factor: torch.Tensor,
    offset_mean: torch.Tensor,
    noise_shape: torch.Tensor,
    noise_rate: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Expose differentiable update inputs to PyTorch gradient checking."""
    layout = GroupLayout((3, 2))
    latent_dim = loading_mean.shape[1]
    observation_posterior = BayesianGaussianObservationPosterior(
        loading=GaussianLoadingPosterior(
            layout=layout,
            mean=loading_mean,
            covariance_factor=covariance_factor,
            loading_mask=torch.ones(
                layout.n_groups,
                latent_dim,
                dtype=torch.bool,
                device=loading_mean.device,
            ),
        ),
        ard=GammaPosterior(
            shape=torch.ones(
                layout.n_groups,
                latent_dim,
                dtype=loading_mean.dtype,
                device=loading_mean.device,
            ),
            rate=torch.ones(
                layout.n_groups,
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
    posterior = update_latent_posterior(observations, observation_posterior)
    return posterior.mean, posterior.covariance_cholesky


class TestUpdateLatentPosterior:
    """Tests for the static latent coordinate update."""

    def test_matches_independent_linear_gaussian_calculation(self) -> None:
        """Posterior statistics agree with direct precision inversion."""
        observations = _make_observations()
        observation_posterior = _make_observation_posterior()
        loading = observation_posterior.loading
        noise_precision = observation_posterior.noise_precision.mean

        expected_precision = torch.eye(2, dtype=torch.float64) + torch.einsum(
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

        posterior = update_latent_posterior(observations, observation_posterior)

        assert posterior.mean.shape == (3, 2)
        assert posterior.covariance_cholesky.shape == (2, 2)
        torch.testing.assert_close(posterior.mean, expected_mean)
        torch.testing.assert_close(posterior.covariance[0], expected_covariance)

    def test_structural_loading_mask_matches_explicit_zero_blocks(self) -> None:
        """Inactive loading blocks have exactly the zero-loading limiting effect."""
        observations = _make_observations()
        loading_mask = torch.tensor([[True, False], [True, True]])
        masked_posterior = _make_observation_posterior(loading_mask=loading_mask)

        observation_mask = masked_posterior.loading.observation_loading_mask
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

        actual = update_latent_posterior(observations, masked_posterior)

        torch.testing.assert_close(actual.mean, expected_mean)
        torch.testing.assert_close(actual.covariance[0], expected_covariance)

    @pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
    def test_preserves_dtype_and_device(self, dtype: torch.dtype) -> None:
        """The update preserves the observation dtype and device."""
        posterior = update_latent_posterior(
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
            _update_for_gradcheck,
            (
                observations,
                loading_mean,
                covariance_factor,
                offset_mean,
                noise_shape,
                noise_rate,
            ),
        )


class TestUpdateLatentPosteriorValidation:
    """Tests for latent-update input validation."""

    @pytest.mark.parametrize(
        "observations", [object(), torch.ones(2, 5, dtype=torch.int64)]
    )
    def test_rejects_invalid_observation_type(self, observations: object) -> None:
        """Observations must be a floating-point tensor."""
        with pytest.raises(TypeError, match="observations must be a"):
            update_latent_posterior(
                observations,  # type: ignore[arg-type]
                _make_observation_posterior(),
            )

    def test_rejects_invalid_posterior_type(self) -> None:
        """The parameter posterior must have the prescribed type."""
        with pytest.raises(TypeError, match="observation_posterior must be a"):
            update_latent_posterior(
                _make_observations(),
                object(),  # type: ignore[arg-type]
            )

    @pytest.mark.parametrize(
        ("observations", "match"),
        [
            (torch.ones(5), "must have shape"),
            (torch.ones(2, 3, 5), "must have shape"),
            (torch.ones(0, 5), "at least one sample"),
            (torch.ones(2, 4), "same observation_dim"),
        ],
    )
    def test_rejects_incompatible_observation_shape(
        self,
        observations: torch.Tensor,
        match: str,
    ) -> None:
        """Observations must follow the feature-last static shape contract."""
        with pytest.raises(ValueError, match=match):
            update_latent_posterior(
                observations.to(torch.float64),
                _make_observation_posterior(),
            )

    def test_rejects_mismatched_dtype(self) -> None:
        """Observations and parameter posterior must share one dtype."""
        with pytest.raises(ValueError, match="identical dtypes"):
            update_latent_posterior(
                _make_observations(dtype=torch.float32),
                _make_observation_posterior(dtype=torch.float64),
            )

    def test_rejects_mismatched_device(self) -> None:
        """Observations and parameter posterior must reside on one device."""
        with pytest.raises(ValueError, match="same device"):
            update_latent_posterior(
                _make_observations(device="meta"),
                _make_observation_posterior(),
            )
