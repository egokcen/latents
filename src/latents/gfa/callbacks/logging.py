"""Logging callback for group factor analysis solvers."""

import logging

from latents._internal.logging import log_event
from latents.gfa.callbacks.base import GFACAVICallback, GFACAVICallbackContext

logger = logging.getLogger(__name__)

_FIT_STARTED = "gfa.cavi.started"
_FIT_CONVERGED = "gfa.cavi.converged"
_FIT_MAX_ITERATIONS = "gfa.cavi.max_iterations"
_FIT_INTERRUPTED = "gfa.cavi.interrupted"
_ELBO_DECREASED = "gfa.cavi.elbo_decreased"
_PRIVATE_VARIANCE_FLOOR_APPLIED = "gfa.cavi.private_variance_floor_applied"


class LoggingCallback(GFACAVICallback):
    """Log group factor analysis solver progress and diagnostics.

    Events are emitted through the `latents.gfa.callbacks.logging` logger and
    propagate through Python's standard logging hierarchy. Latents does not
    install a handler or choose an output destination.

    Numerical diagnostic events are emitted only when their status first
    changes during the current solver invocation. Diagnostics already present
    when continuing a fit are not repeated.

    Examples
    --------
    Configure informational events using the standard library:

    >>> import logging
    >>> from latents.gfa.callbacks.logging import LoggingCallback
    >>> logging.basicConfig(level=logging.INFO)
    >>> callback = LoggingCallback()
    """

    def __init__(self) -> None:
        self._elbo_decrease_reported = False
        self._private_variance_floor_reported = False

    def on_fit_start(self, context: GFACAVICallbackContext) -> None:
        """Log dimensions and progress at the start of fitting."""
        solver_state = context.solver_state
        status = solver_state.status
        latent_mean = solver_state.variational_state.latent_posterior.mean
        group_layout = context.observation_prior.group_layout

        # Existing diagnostics belong to the previous portion of a continued fit.
        self._elbo_decrease_reported = status.elbo_decreased
        self._private_variance_floor_reported = status.private_variance_floor_applied
        log_event(
            logger,
            _FIT_STARTED,
            completed_iterations=status.completed_iterations,
            max_iterations=context.max_iterations,
            n_samples=latent_mean.shape[0],
            observation_dim=group_layout.dim,
            latent_dim=latent_mean.shape[1],
            group_dims=group_layout.dims,
            dtype=str(latent_mean.dtype),
            device=str(latent_mean.device),
            elbo=solver_state.history.elbo[-1].item(),
        )

    def on_iteration_end(self, context: GFACAVICallbackContext) -> None:
        """Log newly encountered numerical diagnostics."""
        solver_state = context.solver_state
        status = solver_state.status
        if status.elbo_decreased and not self._elbo_decrease_reported:
            history = solver_state.history.elbo
            previous_elbo = history[-2].item()
            current_elbo = history[-1].item()
            log_event(
                logger,
                _ELBO_DECREASED,
                level=logging.WARNING,
                iteration=status.completed_iterations,
                previous_elbo=previous_elbo,
                elbo=current_elbo,
                change=current_elbo - previous_elbo,
            )
            self._elbo_decrease_reported = True

        if (
            status.private_variance_floor_applied
            and not self._private_variance_floor_reported
        ):
            log_event(
                logger,
                _PRIVATE_VARIANCE_FLOOR_APPLIED,
                level=logging.WARNING,
                iteration=status.completed_iterations,
            )
            self._private_variance_floor_reported = True

    def on_fit_end(self, context: GFACAVICallbackContext) -> None:
        """Log normal solver termination."""
        solver_state = context.solver_state
        status = solver_state.status
        event = {
            "converged": _FIT_CONVERGED,
            "max_iterations": _FIT_MAX_ITERATIONS,
        }[status.stop_reason]
        log_event(
            logger,
            event,
            completed_iterations=status.completed_iterations,
            elbo=solver_state.history.elbo[-1].item(),
            elbo_decreased=status.elbo_decreased,
            private_variance_floor_applied=status.private_variance_floor_applied,
        )

    def on_fit_interrupt(self, context: GFACAVICallbackContext) -> None:
        """Log interruption after the latest completed iteration."""
        solver_state = context.solver_state
        log_event(
            logger,
            _FIT_INTERRUPTED,
            level=logging.WARNING,
            completed_iterations=solver_state.status.completed_iterations,
            elbo=solver_state.history.elbo[-1].item(),
        )
