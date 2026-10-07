"""Test inference through the Group Factor Analysis model."""

import pytest
import torch

from latents.data import GroupLayout
from latents.gfa._model import GFAModel
from latents.gfa.functional import infer_latent_posterior
from latents.gfa.fitting.initialization import initialize_gfa_variational_state
from latents.observation.gaussian import BayesianGaussianObservationPrior


def _make_observations(*, requires_grad: bool = False) -> torch.Tensor:
    """Construct nonconstant feature-last observations."""
    return torch.tensor(
        [
            [1.0, 2.0, -1.0],
            [-1.0, 1.0, 2.0],
            [2.0, -2.0, 1.0],
            [0.0, 3.0, -2.0],
        ],
        dtype=torch.float64,
        requires_grad=requires_grad,
    )


def _make_prior() -> BayesianGaussianObservationPrior:
    """Construct a homogeneous prior for a small model."""
    return BayesianGaussianObservationPrior.homogeneous(
        GroupLayout((2, 1)),
        2,
        ard_shape=1.0,
        ard_rate=1.0,
        offset_precision=2.0,
        noise_precision_shape=1.0,
        noise_precision_rate=1.0,
        dtype=torch.float64,
    )


def _make_fitted_model() -> GFAModel:
    """Construct a model with deterministic observation-posterior buffers."""
    prior = _make_prior()
    observations = _make_observations()
    variational_state = initialize_gfa_variational_state(
        observations,
        prior,
        generator=torch.Generator().manual_seed(7),
    )
    model = GFAModel.from_prior(prior)
    model._set_observation_posterior(variational_state.observation_posterior)
    return model


class TestGFAModelPosterior:
    """Tests for full latent-posterior inference."""

    def test_matches_functional_inference(self) -> None:
        """Model posterior inference uses the shared numerical kernel."""
        model = _make_fitted_model()
        observations = _make_observations()

        actual = model.posterior(observations)
        expected = infer_latent_posterior(
            observations,
            model.observation_posterior,
        )

        torch.testing.assert_close(actual.mean, expected.mean)
        torch.testing.assert_close(
            actual.covariance_cholesky,
            expected.covariance_cholesky,
        )

    def test_rejects_inference_before_fitting(self) -> None:
        """Full posterior inference requires fitted model parameters."""
        model = GFAModel.from_prior(_make_prior())

        with pytest.raises(RuntimeError, match="must be fitted"):
            model.posterior(_make_observations())


class TestGFAModelForward:
    """Tests for composable posterior-mean inference."""

    def test_returns_posterior_mean(self) -> None:
        """Calling the model returns the inferred latent posterior mean."""
        model = _make_fitted_model()
        observations = _make_observations()

        actual = model(observations)
        expected = model.posterior(observations).mean

        torch.testing.assert_close(actual, expected)

    def test_preserves_observation_gradient_path(self) -> None:
        """Posterior-mean inference remains differentiable through its input."""
        model = _make_fitted_model()
        observations = _make_observations(requires_grad=True)

        model(observations).square().sum().backward()

        assert observations.grad is not None
        assert torch.isfinite(observations.grad).all()
        assert torch.count_nonzero(observations.grad) > 0

    def test_rejects_inference_before_fitting(self) -> None:
        """Calling the model requires fitted model parameters."""
        model = GFAModel.from_prior(_make_prior())

        with pytest.raises(RuntimeError, match="must be fitted"):
            model(_make_observations())
