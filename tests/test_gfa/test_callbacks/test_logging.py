"""Test the group factor analysis logging callback."""

import logging
from dataclasses import replace
from functools import partial

import pytest
import torch

from latents.gfa.callbacks import GFACAVICallback, GFACAVICallbackContext
from latents.gfa.callbacks.logging import LoggingCallback
from latents.gfa.fitting.solvers import CAVI, GFACAVISolverState
from latents.observation.gaussian import BayesianGaussianObservationPrior

_LOGGER_NAME = "latents.gfa.callbacks.logging"


def _make_generator(seed: int = 7) -> torch.Generator:
    """Construct an independently seeded generator."""
    return torch.Generator().manual_seed(seed)


def _make_solver_state(
    observations: torch.Tensor,
    prior: BayesianGaussianObservationPrior,
) -> GFACAVISolverState:
    """Construct a deterministic state after one solver iteration."""
    return CAVI(max_iterations=1).solve(
        observations, prior, generator=_make_generator()
    )


def _return_solver_state(solver_state: GFACAVISolverState) -> GFACAVISolverState:
    """Return a supplied solver state from a test callback factory."""
    return solver_state


def _make_context(
    solver_state: GFACAVISolverState,
    prior: BayesianGaussianObservationPrior,
) -> GFACAVICallbackContext:
    """Construct a callback context around an existing solver state."""
    return GFACAVICallbackContext(
        observation_prior=prior,
        history=solver_state.history,
        status=solver_state.status,
        configuration=solver_state.configuration,
        convergence_baseline=solver_state.convergence_baseline,
        max_iterations=10,
        _solver_state_factory=partial(_return_solver_state, solver_state),
    )


def _record_for_event(
    records: list[logging.LogRecord], event: str
) -> logging.LogRecord:
    """Return the unique record carrying an expected structured event."""
    matching = [
        record for record in records if getattr(record, "latents_event", None) == event
    ]
    assert len(matching) == 1
    return matching[0]


class _InterruptAfterFirstIteration(GFACAVICallback):
    """Simulate a keyboard interrupt after one complete iteration."""

    def on_iteration_end(self, context: GFACAVICallbackContext) -> None:
        """Interrupt after the first iteration becomes available."""
        if context.status.completed_iterations == 1:
            raise KeyboardInterrupt


class TestLoggingCallbackLifecycle:
    """Tests for fit lifecycle logging."""

    def test_logs_start_context_as_text_and_structured_fields(
        self,
        caplog: pytest.LogCaptureFixture,
        cavi_observations: torch.Tensor,
        overcomplete_prior: BayesianGaussianObservationPrior,
    ) -> None:
        """The start event includes dimensions, progress, dtype, and device."""
        callback = LoggingCallback()

        with caplog.at_level(logging.INFO, logger=_LOGGER_NAME):
            CAVI(max_iterations=1).solve(
                cavi_observations,
                overcomplete_prior,
                generator=_make_generator(),
                callbacks=(callback,),
            )

        record = _record_for_event(caplog.records, "gfa.cavi.started")
        assert record.name == _LOGGER_NAME
        assert "completed_iterations=0" in record.getMessage()
        assert "observation_dim=3" in record.getMessage()
        assert "latent_dim=4" in record.getMessage()
        structured_context = record.latents_context
        # Check the complete structured schema separately from readable text.
        assert set(structured_context) == {
            "completed_iterations",
            "max_iterations",
            "n_samples",
            "observation_dim",
            "latent_dim",
            "group_dims",
            "dtype",
            "device",
            "elbo",
        }
        assert structured_context["completed_iterations"] == 0
        assert structured_context["max_iterations"] == 1
        assert structured_context["n_samples"] == 4
        assert structured_context["observation_dim"] == 3
        assert structured_context["latent_dim"] == 4
        assert structured_context["group_dims"] == (2, 1)
        assert structured_context["dtype"] == "torch.float64"
        assert structured_context["device"] == "cpu"
        assert isinstance(structured_context["elbo"], float)

    def test_logs_maximum_iteration_termination(
        self,
        caplog: pytest.LogCaptureFixture,
        cavi_observations: torch.Tensor,
        overcomplete_prior: BayesianGaussianObservationPrior,
    ) -> None:
        """An iteration-limited fit emits its specific terminal event."""
        with caplog.at_level(logging.INFO, logger=_LOGGER_NAME):
            CAVI(max_iterations=1).solve(
                cavi_observations,
                overcomplete_prior,
                generator=_make_generator(),
                callbacks=(LoggingCallback(),),
            )

        record = _record_for_event(caplog.records, "gfa.cavi.max_iterations")
        assert "completed_iterations=1" in record.getMessage()
        assert "elbo=" in record.getMessage()

    def test_logs_converged_termination(
        self,
        caplog: pytest.LogCaptureFixture,
        cavi_observations: torch.Tensor,
        overcomplete_prior: BayesianGaussianObservationPrior,
    ) -> None:
        """A converged status emits its specific terminal event."""
        solver_state = _make_solver_state(cavi_observations, overcomplete_prior)
        solver_state = replace(
            solver_state,
            status=replace(solver_state.status, stop_reason="converged"),
        )

        with caplog.at_level(logging.INFO, logger=_LOGGER_NAME):
            LoggingCallback().on_fit_end(
                _make_context(solver_state, overcomplete_prior)
            )

        record = _record_for_event(caplog.records, "gfa.cavi.converged")
        assert record.latents_context["completed_iterations"] == 1

    def test_logs_interruption_and_solver_reraises(
        self,
        caplog: pytest.LogCaptureFixture,
        cavi_observations: torch.Tensor,
        overcomplete_prior: BayesianGaussianObservationPrior,
    ) -> None:
        """An interrupted fit emits a warning for its completed progress."""
        with (
            caplog.at_level(logging.WARNING, logger=_LOGGER_NAME),
            pytest.raises(KeyboardInterrupt),
        ):
            CAVI(max_iterations=3).solve(
                cavi_observations,
                overcomplete_prior,
                generator=_make_generator(),
                callbacks=(_InterruptAfterFirstIteration(), LoggingCallback()),
            )

        record = _record_for_event(caplog.records, "gfa.cavi.interrupted")
        assert record.levelno == logging.WARNING
        assert record.latents_context["completed_iterations"] == 1


class TestLoggingCallbackDiagnostics:
    """Tests for numerical diagnostic logging."""

    def test_logs_each_new_diagnostic_once(
        self,
        caplog: pytest.LogCaptureFixture,
        cavi_observations: torch.Tensor,
        overcomplete_prior: BayesianGaussianObservationPrior,
    ) -> None:
        """Cumulative status fields produce one warning on their first change."""
        solver_state = _make_solver_state(cavi_observations, overcomplete_prior)
        active_status = replace(
            solver_state.status,
            stop_reason=None,
            elbo_decreased=False,
            private_variance_floor_applied=False,
        )
        active_state = replace(solver_state, status=active_status)
        decreased_history = solver_state.history.elbo.clone()
        decreased_history[-1] = decreased_history[-2] - 1.0
        diagnostic_state = replace(
            solver_state,
            history=replace(solver_state.history, elbo=decreased_history),
            status=replace(
                active_status,
                elbo_decreased=True,
                private_variance_floor_applied=True,
            ),
        )
        callback = LoggingCallback()

        with caplog.at_level(logging.WARNING, logger=_LOGGER_NAME):
            callback.on_fit_start(_make_context(active_state, overcomplete_prior))
            callback.on_iteration_end(
                _make_context(diagnostic_state, overcomplete_prior)
            )
            callback.on_iteration_end(
                _make_context(diagnostic_state, overcomplete_prior)
            )

        _record_for_event(caplog.records, "gfa.cavi.elbo_decreased")
        _record_for_event(caplog.records, "gfa.cavi.private_variance_floor_applied")

    def test_does_not_repeat_restored_diagnostics(
        self,
        caplog: pytest.LogCaptureFixture,
        cavi_observations: torch.Tensor,
        overcomplete_prior: BayesianGaussianObservationPrior,
    ) -> None:
        """Continuation does not re-report diagnostics from earlier iterations."""
        solver_state = _make_solver_state(cavi_observations, overcomplete_prior)
        solver_state = replace(
            solver_state,
            status=replace(
                solver_state.status,
                stop_reason=None,
                elbo_decreased=True,
                private_variance_floor_applied=True,
            ),
        )
        context = _make_context(solver_state, overcomplete_prior)
        callback = LoggingCallback()

        with caplog.at_level(logging.WARNING, logger=_LOGGER_NAME):
            callback.on_fit_start(context)
            callback.on_iteration_end(context)

        assert not caplog.records
