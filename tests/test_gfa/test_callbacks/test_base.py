"""Test base callback behavior for group factor analysis solvers."""

from typing import Literal

import pytest
import torch

from latents.gfa.callbacks import GFACAVICallback, GFACAVICallbackContext
from latents.gfa.fitting.initialization import initialize_gfa_variational_state
from latents.gfa.fitting.solvers import CAVI, GFACAVISolverState
from latents.gfa.fitting.variational import GFAVariationalState
from latents.observation.gaussian import BayesianGaussianObservationPrior

StopReason = Literal["interrupted", "converged", "max_iterations"] | None
CallbackEvent = tuple[str, str, int, StopReason]


def _make_generator(seed: int = 7) -> torch.Generator:
    """Construct an independently seeded generator."""
    return torch.Generator().manual_seed(seed)


def _variational_tensors(
    variational_state: GFAVariationalState,
) -> tuple[torch.Tensor, ...]:
    """Collect posterior tensors for exact trajectory comparisons."""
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
    """Record lifecycle calls and the contexts supplied to them."""

    def __init__(self, name: str, events: list[CallbackEvent]) -> None:
        self.name = name
        self.events = events
        self.contexts: list[GFACAVICallbackContext] = []

    def _record(self, method: str, context: GFACAVICallbackContext) -> None:
        self.contexts.append(context)
        status = context.status
        self.events.append(
            (self.name, method, status.completed_iterations, status.stop_reason)
        )

    def on_fit_start(self, context: GFACAVICallbackContext) -> None:
        """Record fit initialization."""
        self._record("start", context)

    def on_iteration_end(self, context: GFACAVICallbackContext) -> None:
        """Record a completed iteration."""
        self._record("iteration", context)

    def on_fit_end(self, context: GFACAVICallbackContext) -> None:
        """Record normal fit termination."""
        self._record("end", context)

    def on_fit_interrupt(self, context: GFACAVICallbackContext) -> None:
        """Record interrupted fit termination."""
        self._record("interrupt", context)


class _StartOnlyCallback(GFACAVICallback):
    """Override one hook to exercise the no-op defaults."""

    def __init__(self) -> None:
        self.start_count = 0

    def on_fit_start(self, _context: GFACAVICallbackContext) -> None:
        """Count fit starts."""
        self.start_count += 1


class _InterruptingCallback(GFACAVICallback):
    """Interrupt fitting after its first completed iteration."""

    def __init__(self) -> None:
        self.interrupt_context: GFACAVICallbackContext | None = None

    def on_iteration_end(self, context: GFACAVICallbackContext) -> None:
        """Simulate a user interrupt after one complete iteration."""
        if context.status.completed_iterations == 1:
            raise KeyboardInterrupt

    def on_fit_interrupt(self, context: GFACAVICallbackContext) -> None:
        """Retain the resumable interrupted solver state."""
        self.interrupt_context = context


class _CountingSolverStateFactory:
    """Record how often a callback context requests complete solver state."""

    def __init__(self, solver_state: GFACAVISolverState) -> None:
        self.solver_state = solver_state
        self.calls = 0

    def __call__(self) -> GFACAVISolverState:
        """Return the state and record the deferred construction request."""
        self.calls += 1
        return self.solver_state


class TestGFACAVICallbackLifecycle:
    """Tests for normal callback lifecycle behavior."""

    def test_invokes_callbacks_in_order_with_completed_history(
        self,
        cavi_observations: torch.Tensor,
        overcomplete_prior: BayesianGaussianObservationPrior,
    ) -> None:
        """Hooks follow callback order and expose only completed iterations."""
        events: list[CallbackEvent] = []
        first = _RecordingCallback("first", events)
        second = _RecordingCallback("second", events)

        CAVI(max_iterations=2, relative_tolerance=0.0).solve(
            cavi_observations,
            overcomplete_prior,
            generator=_make_generator(),
            callbacks=(first, second),
        )

        assert events == [
            ("first", "start", 0, None),
            ("second", "start", 0, None),
            ("first", "iteration", 1, None),
            ("second", "iteration", 1, None),
            ("first", "iteration", 2, "max_iterations"),
            ("second", "iteration", 2, "max_iterations"),
            ("first", "end", 2, "max_iterations"),
            ("second", "end", 2, "max_iterations"),
        ]
        for context in (*first.contexts, *second.contexts):
            completed = context.status.completed_iterations
            # History contains the initialization plus one value per iteration.
            assert context.history.elbo.shape == (completed + 1,)
            assert context.observation_prior is overcomplete_prior
            assert context.max_iterations == 2

    def test_reconstructs_complete_solver_state_once_when_requested(
        self,
        cavi_observations: torch.Tensor,
        overcomplete_prior: BayesianGaussianObservationPrior,
    ) -> None:
        """Complete state is deferred and cached within one lifecycle event."""
        solver_state = CAVI(max_iterations=1).solve(
            cavi_observations,
            overcomplete_prior,
            generator=_make_generator(),
        )
        factory = _CountingSolverStateFactory(solver_state)
        context = GFACAVICallbackContext(
            observation_prior=overcomplete_prior,
            history=solver_state.history,
            status=solver_state.status,
            configuration=solver_state.configuration,
            convergence_baseline=solver_state.convergence_baseline,
            max_iterations=1,
            _solver_state_factory=factory,
        )

        # Lightweight progress metadata does not request the complete state.
        assert context.status is solver_state.status
        assert context.history is solver_state.history
        assert factory.calls == 0

        assert context.solver_state is solver_state
        assert context.solver_state is solver_state
        assert factory.calls == 1

    def test_resume_starts_from_restored_iteration(
        self,
        cavi_observations: torch.Tensor,
        overcomplete_prior: BayesianGaussianObservationPrior,
    ) -> None:
        """Continuation starts with the restored progress marked active."""
        partial = CAVI(max_iterations=2, relative_tolerance=0.0).solve(
            cavi_observations, overcomplete_prior, generator=_make_generator()
        )
        events: list[CallbackEvent] = []
        callback = _RecordingCallback("callback", events)

        CAVI(max_iterations=4, relative_tolerance=0.0).solve(
            cavi_observations,
            overcomplete_prior,
            resume=partial,
            callbacks=(callback,),
        )

        assert events == [
            ("callback", "start", 2, None),
            ("callback", "iteration", 3, None),
            ("callback", "iteration", 4, "max_iterations"),
            ("callback", "end", 4, "max_iterations"),
        ]

    def test_final_iteration_reports_convergence_before_fit_end(
        self,
        cavi_observations: torch.Tensor,
        overcomplete_prior: BayesianGaussianObservationPrior,
    ) -> None:
        """The iteration and fit-end hooks receive the converged status."""
        initial = initialize_gfa_variational_state(
            cavi_observations, overcomplete_prior, generator=_make_generator()
        )
        reference = CAVI(max_iterations=3, relative_tolerance=0.0).solve(
            cavi_observations, overcomplete_prior, initial=initial
        )
        # The third iteration is the first one eligible for convergence.
        third_iteration_change = abs(
            (reference.history.elbo[3] - reference.history.elbo[2]).item()
        )
        events: list[CallbackEvent] = []
        callback = _RecordingCallback("callback", events)

        CAVI(
            max_iterations=4,
            relative_tolerance=0.0,
            absolute_tolerance=third_iteration_change,
        ).solve(
            cavi_observations,
            overcomplete_prior,
            initial=initial,
            callbacks=(callback,),
        )

        assert events[-2:] == [
            ("callback", "iteration", 3, "converged"),
            ("callback", "end", 3, "converged"),
        ]

    def test_subclass_may_override_only_selected_hooks(
        self,
        cavi_observations: torch.Tensor,
        overcomplete_prior: BayesianGaussianObservationPrior,
    ) -> None:
        """Inherited no-op hooks require no boilerplate overrides."""
        callback = _StartOnlyCallback()

        CAVI(max_iterations=1).solve(
            cavi_observations,
            overcomplete_prior,
            generator=_make_generator(),
            callbacks=(callback,),
        )

        assert callback.start_count == 1

    def test_no_op_callback_does_not_change_trajectory(
        self,
        cavi_observations: torch.Tensor,
        overcomplete_prior: BayesianGaussianObservationPrior,
    ) -> None:
        """Observing the lifecycle leaves numerical results unchanged."""
        initial = initialize_gfa_variational_state(
            cavi_observations, overcomplete_prior, generator=_make_generator()
        )
        solver = CAVI(max_iterations=3, relative_tolerance=0.0)

        expected = solver.solve(cavi_observations, overcomplete_prior, initial=initial)
        actual = solver.solve(
            cavi_observations,
            overcomplete_prior,
            initial=initial,
            callbacks=(GFACAVICallback(),),
        )

        torch.testing.assert_close(
            actual.history.elbo, expected.history.elbo, rtol=0, atol=0
        )
        for actual_tensor, expected_tensor in zip(
            _variational_tensors(actual.variational_state),
            _variational_tensors(expected.variational_state),
            strict=True,
        ):
            torch.testing.assert_close(actual_tensor, expected_tensor, rtol=0, atol=0)
        assert actual.status == expected.status
        assert actual.convergence_baseline == expected.convergence_baseline


class TestGFACAVICallbackInterrupt:
    """Tests for interrupted callback lifecycle behavior."""

    def test_reports_latest_completed_iteration_and_reraises(
        self,
        cavi_observations: torch.Tensor,
        overcomplete_prior: BayesianGaussianObservationPrior,
    ) -> None:
        """An interrupt hook receives resumable progress before propagation."""
        callback = _InterruptingCallback()

        with pytest.raises(KeyboardInterrupt):
            CAVI(max_iterations=3).solve(
                cavi_observations,
                overcomplete_prior,
                generator=_make_generator(),
                callbacks=(callback,),
            )

        assert callback.interrupt_context is not None
        solver_state = callback.interrupt_context.solver_state
        assert solver_state.status.completed_iterations == 1
        assert solver_state.status.stop_reason == "interrupted"
        assert solver_state.history.elbo.shape == (2,)


class TestGFACAVICallbackValidation:
    """Tests for callback input validation."""

    def test_rejects_non_sequence(
        self,
        cavi_observations: torch.Tensor,
        overcomplete_prior: BayesianGaussianObservationPrior,
    ) -> None:
        """Callbacks must be supplied as a sequence."""
        with pytest.raises(TypeError, match="callbacks must be a sequence"):
            CAVI(max_iterations=1).solve(
                cavi_observations,
                overcomplete_prior,
                generator=_make_generator(),
                callbacks=None,  # type: ignore[arg-type]
            )

    def test_rejects_incompatible_callback(
        self,
        cavi_observations: torch.Tensor,
        overcomplete_prior: BayesianGaussianObservationPrior,
    ) -> None:
        """Every sequence element must implement the callback contract."""
        with pytest.raises(TypeError, match="only GFACAVICallback"):
            CAVI(max_iterations=1).solve(
                cavi_observations,
                overcomplete_prior,
                generator=_make_generator(),
                callbacks=(object(),),  # type: ignore[arg-type]
            )
