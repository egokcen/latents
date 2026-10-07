"""Test Group Factor Analysis model fitting."""

import pytest
import torch

from latents.data import GroupLayout
from latents.gfa._model import GFAModel
from latents.gfa.callbacks import GFACAVICallback, GFACAVICallbackContext
from latents.gfa.fitting.initialization import initialize_gfa_variational_state
from latents.gfa.fitting.solvers import CAVI
from latents.gfa.fitting.variational import GFAVariationalState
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


class _RecordingCallback(GFACAVICallback):
    """Record the lifecycle stage and completed iteration of each callback."""

    def __init__(self) -> None:
        self.events: list[tuple[str, int]] = []

    def _record(self, stage: str, context: GFACAVICallbackContext) -> None:
        completed_iterations = context.solver_state.status.completed_iterations
        self.events.append((stage, completed_iterations))

    def on_fit_start(self, context: GFACAVICallbackContext) -> None:
        """Record fit initialization."""
        self._record("start", context)

    def on_iteration_end(self, context: GFACAVICallbackContext) -> None:
        """Record a completed solver iteration."""
        self._record("iteration", context)

    def on_fit_end(self, context: GFACAVICallbackContext) -> None:
        """Record normal fit termination."""
        self._record("end", context)


class _InterruptAfterFirstIteration(GFACAVICallback):
    """Simulate an interrupt after the first complete solver iteration."""

    def on_iteration_end(self, context: GFACAVICallbackContext) -> None:
        """Interrupt once the solver exposes its first complete iteration."""
        if context.solver_state.status.completed_iterations == 1:
            raise KeyboardInterrupt


@pytest.mark.fit
class TestGFAModelFit:
    """Tests for fitting through the model interface."""

    def test_uses_default_solver(self) -> None:
        """Ordinary fitting converges without an explicit solver."""
        model = GFAModel.from_prior(_make_prior())

        result = model.fit(_make_observations(), seed=7)

        assert model.is_fitted
        assert result.status.converged
        assert result.status.completed_iterations < 10_000

    def test_stores_model_posterior_and_returns_fit_outputs(self) -> None:
        """A successful fit separates persistent and data-specific outputs."""
        model = GFAModel.from_prior(_make_prior())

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

    def test_seeded_fit_is_reproducible_and_isolated(self) -> None:
        """A fixed seed reproduces fits without advancing global random state."""
        observations = _make_observations()
        prior = _make_prior()
        global_generator_state = torch.random.get_rng_state().clone()

        first_model = GFAModel.from_prior(prior)
        first_result = first_model.fit(
            observations,
            solver=CAVI(max_iterations=2),
            seed=19,
        )
        assert torch.equal(torch.random.get_rng_state(), global_generator_state)

        second_model = GFAModel.from_prior(prior)
        second_result = second_model.fit(
            observations,
            solver=CAVI(max_iterations=2),
            seed=19,
        )
        assert torch.equal(torch.random.get_rng_state(), global_generator_state)

        torch.testing.assert_close(
            first_result.history.elbo, second_result.history.elbo
        )
        first_variational_state = GFAVariationalState(
            observation_posterior=first_model.observation_posterior,
            latent_posterior=first_result.training_posterior,
        )
        second_variational_state = GFAVariationalState(
            observation_posterior=second_model.observation_posterior,
            latent_posterior=second_result.training_posterior,
        )
        for first, second in zip(
            _variational_tensors(first_variational_state),
            _variational_tensors(second_variational_state),
            strict=True,
        ):
            torch.testing.assert_close(first, second)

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
        model = GFAModel.from_prior(prior)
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

    def test_continuation_matches_direct_solver(self) -> None:
        """Model fitting delegates seamless continuation to the solver."""
        observations = _make_observations()
        prior = _make_prior()
        partial = CAVI(max_iterations=1).solve(
            observations,
            prior,
            generator=_make_generator(),
        )
        continuing_solver = CAVI(max_iterations=3)

        expected = continuing_solver.solve(observations, prior, resume=partial)
        model = GFAModel.from_prior(prior)
        result = model.fit(
            observations,
            solver=continuing_solver,
            resume=partial,
        )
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

    def test_forwards_callbacks_to_solver(self) -> None:
        """Model fitting exposes the solver's complete callback lifecycle."""
        callback = _RecordingCallback()

        GFAModel.from_prior(_make_prior()).fit(
            _make_observations(),
            solver=CAVI(max_iterations=2),
            seed=7,
            callbacks=(callback,),
        )

        assert callback.events == [
            ("start", 0),
            ("iteration", 1),
            ("iteration", 2),
            ("end", 2),
        ]

    def test_interrupted_fit_leaves_unfitted_model_unchanged(self) -> None:
        """An interrupted initial fit leaves the model without fitted results."""
        model = GFAModel.from_prior(_make_prior())

        with pytest.raises(KeyboardInterrupt):
            model.fit(
                _make_observations(),
                solver=CAVI(max_iterations=2),
                seed=7,
                callbacks=(_InterruptAfterFirstIteration(),),
            )

        assert not model.is_fitted

    def test_interrupted_refit_preserves_previous_fit(self) -> None:
        """An interrupted refit preserves the previous successful fit."""
        model = GFAModel.from_prior(_make_prior())
        model.fit(
            _make_observations(),
            solver=CAVI(max_iterations=1),
            seed=7,
        )
        existing_model_state = {
            name: tensor.clone() for name, tensor in model.state_dict().items()
        }

        with pytest.raises(KeyboardInterrupt):
            model.fit(
                _make_observations(),
                solver=CAVI(max_iterations=2),
                seed=13,
                callbacks=(_InterruptAfterFirstIteration(),),
            )

        assert model.is_fitted
        assert model.state_dict().keys() == existing_model_state.keys()
        for name, tensor in model.state_dict().items():
            torch.testing.assert_close(tensor, existing_model_state[name])

    def test_failed_fit_leaves_unfitted_model_unchanged(self) -> None:
        """A solver failure does not store partial fitting results."""
        model = GFAModel.from_prior(_make_prior())
        incompatible_observations = _make_observations().to(torch.float32)

        with pytest.raises(ValueError, match="dtypes"):
            model.fit(
                incompatible_observations,
                solver=CAVI(max_iterations=1),
                seed=7,
            )

        assert not model.is_fitted

    def test_failed_refit_preserves_existing_posterior(self) -> None:
        """A failed refit preserves the last successful model posterior."""
        model = GFAModel.from_prior(_make_prior())
        model.fit(
            _make_observations(),
            solver=CAVI(max_iterations=1),
            seed=7,
        )
        existing_loading_mean = model.observation_posterior.loading.mean.clone()

        with pytest.raises(ValueError, match="dtypes"):
            model.fit(
                _make_observations().to(torch.float32),
                solver=CAVI(max_iterations=1),
                seed=7,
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
            GFAModel.from_prior(_make_prior()).fit(  # type: ignore[arg-type]
                _make_observations(),
                solver=object(),
                seed=7,
            )

    def test_rejects_invalid_seed_type(self) -> None:
        """Model fitting accepts only integer seeds or `None`."""
        with pytest.raises(TypeError, match="seed"):
            GFAModel.from_prior(_make_prior()).fit(
                _make_observations(),
                solver=CAVI(max_iterations=1),
                seed=True,
            )

    def test_rejects_invalid_generator_type(self) -> None:
        """Model fitting accepts only PyTorch generators or `None`."""
        with pytest.raises(TypeError, match="generator"):
            GFAModel.from_prior(_make_prior()).fit(
                _make_observations(),
                solver=CAVI(max_iterations=1),
                generator=object(),  # type: ignore[arg-type]
            )

    def test_rejects_seed_with_generator(self) -> None:
        """A fit cannot select two random initialization streams."""
        with pytest.raises(ValueError, match="mutually exclusive"):
            GFAModel.from_prior(_make_prior()).fit(
                _make_observations(),
                solver=CAVI(max_iterations=1),
                seed=7,
                generator=_make_generator(),
            )

    def test_rejects_seed_with_warm_start(self) -> None:
        """A warm start cannot also request randomized initialization."""
        observations = _make_observations()
        prior = _make_prior()
        initial = initialize_gfa_variational_state(
            observations,
            prior,
            generator=_make_generator(),
        )

        with pytest.raises(ValueError, match="fresh initialization"):
            GFAModel.from_prior(prior).fit(
                observations,
                solver=CAVI(max_iterations=1),
                seed=7,
                initial=initial,
            )

    def test_rejects_generator_with_continuation(self) -> None:
        """A continuation cannot also request randomized initialization."""
        observations = _make_observations()
        prior = _make_prior()
        partial = CAVI(max_iterations=1).solve(
            observations,
            prior,
            generator=_make_generator(),
        )

        with pytest.raises(ValueError, match="fresh initialization"):
            GFAModel.from_prior(prior).fit(
                observations,
                solver=CAVI(max_iterations=2),
                generator=_make_generator(13),
                resume=partial,
            )

    def test_rejects_initial_posterior_with_continuation(self) -> None:
        """A continuation cannot also start a new fit from posterior values."""
        observations = _make_observations()
        prior = _make_prior()
        partial = CAVI(max_iterations=1).solve(
            observations,
            prior,
            generator=_make_generator(),
        )

        with pytest.raises(ValueError, match="mutually exclusive"):
            GFAModel.from_prior(prior).fit(
                observations,
                solver=CAVI(max_iterations=2),
                initial=partial.variational_state,
                resume=partial,
            )
