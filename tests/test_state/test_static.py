"""Test static latent-state components."""

from dataclasses import replace

import pytest
import torch

from latents.distributions import FullCovarianceGaussianPosterior
from latents.state import StaticLatentPosterior, StaticLatentPrior


def _make_posterior(
    *,
    dtype: torch.dtype = torch.float32,
) -> StaticLatentPosterior:
    """Construct a static latent posterior for focused tests."""
    return StaticLatentPosterior(
        mean=torch.tensor(
            [
                [1.0, 2.0, 3.0],
                [2.0, 1.0, 0.0],
                [-1.0, 0.5, 2.0],
                [0.0, -2.0, 1.0],
            ],
            dtype=dtype,
        ),
        covariance_cholesky=torch.tensor(
            [[1.0, 0.0, 0.0], [0.25, 1.5, 0.0], [-0.5, 0.75, 2.0]],
            dtype=dtype,
        ),
    )


class TestStaticLatentPrior:
    """Tests for independent standard-normal static latent priors."""

    @pytest.mark.parametrize("sample_shape", [(), (4,), (2, 3)])
    def test_sample_uses_feature_last_shape(
        self,
        sample_shape: tuple[int, ...],
    ) -> None:
        """Dataset draws lead the sample and latent dimensions."""
        prior = StaticLatentPrior()

        sample = prior.sample(
            n_samples=5,
            latent_dim=3,
            sample_shape=sample_shape,
            generator=torch.Generator().manual_seed(42),
        )

        assert sample.shape == (*sample_shape, 5, 3)

    def test_sample_does_not_track_gradients(self) -> None:
        """A fixed standard-normal prior has no upstream gradient target."""
        sample = StaticLatentPrior().sample(
            n_samples=5,
            latent_dim=3,
            generator=torch.Generator().manual_seed(42),
        )

        assert not sample.requires_grad

    def test_sampling_with_seeded_generators_is_reproducible(self) -> None:
        """Equivalent local generator states reproduce the latent draws."""
        prior = StaticLatentPrior()

        sample_1 = prior.sample(
            n_samples=5,
            latent_dim=3,
            generator=torch.Generator().manual_seed(42),
        )
        sample_2 = prior.sample(
            n_samples=5,
            latent_dim=3,
            generator=torch.Generator().manual_seed(42),
        )

        torch.testing.assert_close(sample_1, sample_2, rtol=0, atol=0)

    @pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
    def test_preserves_requested_dtype_and_device(self, dtype: torch.dtype) -> None:
        """Latent draws use the requested floating-point tensor options."""
        prior = StaticLatentPrior()

        sample = prior.sample(
            n_samples=5,
            latent_dim=3,
            generator=torch.Generator().manual_seed(42),
            dtype=dtype,
            device="cpu",
        )

        assert sample.dtype == dtype
        assert sample.device.type == "cpu"

    @pytest.mark.parametrize("name", ["n_samples", "latent_dim"])
    @pytest.mark.parametrize("value", [0, -1])
    def test_rejects_nonpositive_dimensions(
        self,
        name: str,
        value: int,
    ) -> None:
        """`n_samples` and `latent_dim` must be positive."""
        dimensions = {"n_samples": 5, "latent_dim": 3}
        dimensions[name] = value

        with pytest.raises(ValueError, match=f"{name} must be positive"):
            StaticLatentPrior().sample(**dimensions)

    @pytest.mark.parametrize("name", ["n_samples", "latent_dim"])
    @pytest.mark.parametrize("value", [3.0, True])
    def test_rejects_noninteger_dimensions(
        self,
        name: str,
        value: object,
    ) -> None:
        """`n_samples` and `latent_dim` must be integers, not floats or Booleans."""
        dimensions: dict[str, object] = {"n_samples": 5, "latent_dim": 3}
        dimensions[name] = value

        with pytest.raises(TypeError, match=f"{name} must be an integer"):
            StaticLatentPrior().sample(**dimensions)  # type: ignore[arg-type]

    def test_rejects_nonfloating_dtype(self) -> None:
        """Latent draws require a floating-point dtype."""
        with pytest.raises(TypeError, match=r"floating-point torch\.dtype"):
            StaticLatentPrior().sample(
                n_samples=5,
                latent_dim=3,
                dtype=torch.int64,
            )


class TestStaticLatentPosterior:
    """Tests for static latent posterior statistics."""

    def test_specializes_full_covariance_posterior(self) -> None:
        """Static posteriors retain the generic Gaussian posterior contract."""
        posterior = _make_posterior()

        assert isinstance(posterior, FullCovarianceGaussianPosterior)

    def test_construction_preserves_parameters_and_dimensions(self) -> None:
        """Construction retains tensors and derives sample and latent dimensions."""
        mean = torch.ones(5, 3)
        covariance_cholesky = torch.eye(3)

        posterior = StaticLatentPosterior(
            mean=mean,
            covariance_cholesky=covariance_cholesky,
        )

        assert posterior.mean is mean
        assert posterior.covariance_cholesky is covariance_cholesky
        assert posterior.n_samples == 5
        assert posterior.latent_dim == 3

    def test_inherited_statistics_use_shared_covariance(self) -> None:
        """Per-sample statistics broadcast the shared covariance correctly."""
        posterior = _make_posterior()
        shared_covariance = (
            posterior.covariance_cholesky @ posterior.covariance_cholesky.mT
        )
        expected_covariance = shared_covariance.expand(4, 3, 3)
        expected_second_moment = expected_covariance + (
            posterior.mean.unsqueeze(-1) * posterior.mean.unsqueeze(-2)
        )

        assert posterior.covariance_cholesky.shape == (3, 3)
        assert posterior.covariance.shape == (4, 3, 3)
        torch.testing.assert_close(posterior.covariance, expected_covariance)
        torch.testing.assert_close(posterior.second_moment, expected_second_moment)

    def test_summed_second_moment_matches_independent_calculation(self) -> None:
        """The sufficient statistic sums covariance and mean contributions."""
        posterior = _make_posterior()
        shared_covariance = (
            posterior.covariance_cholesky @ posterior.covariance_cholesky.mT
        )
        expected = (
            posterior.n_samples * shared_covariance + posterior.mean.mT @ posterior.mean
        )

        assert posterior.summed_second_moment.shape == (3, 3)
        torch.testing.assert_close(posterior.summed_second_moment, expected)

    def test_summed_second_moment_preserves_autograd(self) -> None:
        """The sufficient statistic remains connected to both parameters."""
        mean = torch.randn(5, 3, dtype=torch.float64, requires_grad=True)
        covariance_cholesky = torch.tensor(
            [[1.0, 0.0, 0.0], [0.2, 1.5, 0.0], [-0.3, 0.4, 2.0]],
            dtype=torch.float64,
            requires_grad=True,
        )
        posterior = StaticLatentPosterior(
            mean=mean,
            covariance_cholesky=covariance_cholesky,
        )

        mean_gradient, factor_gradient = torch.autograd.grad(
            posterior.summed_second_moment.sum(),
            (mean, covariance_cholesky),
        )

        assert torch.isfinite(mean_gradient).all()
        assert torch.isfinite(factor_gradient).all()

    def test_inherited_sampling_preserves_static_dimensions(self) -> None:
        """Draws retain the posterior's data-sample and latent dimensions."""
        posterior = _make_posterior()

        sample = posterior.rsample(
            (2, 5),
            generator=torch.Generator().manual_seed(42),
        )

        assert sample.shape == (2, 5, posterior.n_samples, posterior.latent_dim)

    @pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
    def test_preserves_dtype_and_device(self, dtype: torch.dtype) -> None:
        """Posterior statistics preserve parameter dtype and device."""
        posterior = _make_posterior(dtype=dtype)

        for tensor in (
            posterior.covariance,
            posterior.second_moment,
            posterior.summed_second_moment,
        ):
            assert tensor.dtype == dtype
            assert tensor.device.type == "cpu"

    def test_uses_identity_equality(self) -> None:
        """Equivalent static posteriors compare by identity."""
        posterior = _make_posterior()

        assert posterior == posterior
        assert posterior != replace(posterior)


class TestStaticLatentPosteriorValidation:
    """Tests for the static posterior shape contract."""

    @pytest.mark.parametrize("mean", [torch.ones(3), torch.ones(2, 4, 3)])
    def test_rejects_non_matrix_mean(self, mean: torch.Tensor) -> None:
        """Static posterior means have only sample and latent dimensions."""
        covariance_cholesky = torch.eye(3)

        with pytest.raises(ValueError, match=r"mean must have shape \(n_samples"):
            StaticLatentPosterior(
                mean=mean,
                covariance_cholesky=covariance_cholesky,
            )

    def test_rejects_batched_covariance_factor(self) -> None:
        """Static samples must share one covariance factor."""
        with pytest.raises(ValueError, match="covariance_cholesky must have shape"):
            StaticLatentPosterior(
                mean=torch.ones(4, 3),
                covariance_cholesky=torch.eye(3).expand(4, 3, 3),
            )

    @pytest.mark.parametrize(
        ("mean", "covariance_cholesky", "match"),
        [
            (torch.ones(0, 3), torch.eye(3), "at least one sample"),
            (torch.ones(4, 0), torch.empty(0, 0), "at least one latent dimension"),
        ],
    )
    def test_rejects_empty_dimensions(
        self,
        mean: torch.Tensor,
        covariance_cholesky: torch.Tensor,
        match: str,
    ) -> None:
        """The sample and latent dimensions must both be nonempty."""
        with pytest.raises(ValueError, match=match):
            StaticLatentPosterior(
                mean=mean,
                covariance_cholesky=covariance_cholesky,
            )
