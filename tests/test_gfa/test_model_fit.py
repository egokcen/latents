"""Test Group Factor Analysis model fitting."""

import pytest
import torch

from latents.data import GroupLayout
from latents.gfa._model import GFAModel
from latents.gfa.initialization import initialize_gfa_variational_state
from latents.gfa.solvers import CAVI
from latents.gfa.variational import GFAVariationalState
from latents.observation.gaussian import BayesianGaussianObservationPrior


def _make_observations() -> torch.Tensor:
    """Construct nonconstant feature-last observations."""
    return torch.tensor(
        [
            [1.0, 2.0, -1.0],
            [-1.0, 1.0, 2.0],
            [2.0, -2.0, 1.0],
            [0.0, 3.0, -2.0],
        ],
        dtype=torch.float64,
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


def _make_generator(seed: int = 7) -> torch.Generator:
    """Construct an independently seeded generator."""
    return torch.Generator().manual_seed(seed)


def _variational_tensors(
    variational_state: GFAVariationalState,
) -> tuple[torch.Tensor, ...]:
    """Collect variational tensors for focused comparisons."""
    observation_posterior = variational_state.observation_posterior
    latent_posterior = variational_state.latent_posterior
    return (
        observation_posterior.loading.mean,
        observation_posterior.loading.covariance_factor,
        observation_posterior.ard.shape,
        observation_posterior.ard.rate,
        observation_posterior.offset.mean,
        observation_posterior.offset.std,
        observation_posterior.noise_precision.shape,
        observation_posterior.noise_precision.rate,
        latent_posterior.mean,
        latent_posterior.covariance_cholesky,
    )


@pytest.mark.fit
class TestGFAModelFit:
    """Tests for fitting through the model interface."""

    def test_stores_model_posterior_and_returns_fit_outputs(self) -> None:
        """A successful fit separates persistent and data-specific outputs."""
        model = GFAModel(_make_prior())

        result = model.fit(
            _make_observations(),
            solver=CAVI(max_iterations=2),
            generator=_make_generator(),
        )

        assert model.is_fitted
        assert result.status.completed_iterations == 2
        assert result.history.elbo.shape == (3,)
        assert result.training_posterior.n_samples == 4
        assert result.training_posterior.latent_dim == model.latent_dim
        assert model.observation_posterior.observation_dim == model.observation_dim

    def test_explicit_warm_start_matches_direct_solver(self) -> None:
        """Model fitting delegates warm-start behavior to the solver unchanged."""
        observations = _make_observations()
        prior = _make_prior()
        solver = CAVI(max_iterations=2)
        initial = initialize_gfa_variational_state(
            observations,
            prior,
            generator=_make_generator(13),
        )

        expected = solver.solve(observations, prior, initial=initial)
        model = GFAModel(prior)
        result = model.fit(observations, solver=solver, initial=initial)
        actual_variational_state = GFAVariationalState(
            observation_posterior=model.observation_posterior,
            latent_posterior=result.training_posterior,
        )

        torch.testing.assert_close(result.history.elbo, expected.history.elbo)
        assert result.status == expected.status
        for actual, expected_tensor in zip(
            _variational_tensors(actual_variational_state),
            _variational_tensors(expected.variational_state),
            strict=True,
        ):
            torch.testing.assert_close(actual, expected_tensor)

    def test_failed_fit_leaves_unfitted_model_unchanged(self) -> None:
        """A solver failure does not install a partial posterior."""
        model = GFAModel(_make_prior())
        incompatible_observations = _make_observations().to(torch.float32)

        with pytest.raises(ValueError, match="dtypes"):
            model.fit(
                incompatible_observations,
                solver=CAVI(max_iterations=1),
                generator=_make_generator(),
            )

        assert not model.is_fitted

    def test_failed_refit_preserves_existing_posterior(self) -> None:
        """A failed refit preserves the last successful model posterior."""
        model = GFAModel(_make_prior())
        model.fit(
            _make_observations(),
            solver=CAVI(max_iterations=1),
            generator=_make_generator(),
        )
        existing_loading_mean = model.observation_posterior.loading.mean.clone()

        with pytest.raises(ValueError, match="dtypes"):
            model.fit(
                _make_observations().to(torch.float32),
                solver=CAVI(max_iterations=1),
                generator=_make_generator(),
            )

        torch.testing.assert_close(
            model.observation_posterior.loading.mean,
            existing_loading_mean,
        )


@pytest.mark.fit
class TestGFAModelFitValidation:
    """Tests for model fitting input validation."""

    def test_rejects_invalid_solver_type(self) -> None:
        """Fitting requires a supported solver object."""
        with pytest.raises(TypeError, match="solver"):
            GFAModel(_make_prior()).fit(  # type: ignore[arg-type]
                _make_observations(),
                solver=object(),
                generator=_make_generator(),
            )
