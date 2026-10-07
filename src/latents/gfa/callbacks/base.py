"""Base callback interfaces for Group Factor Analysis solvers."""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

from latents.observation.gaussian import BayesianGaussianObservationPrior

if TYPE_CHECKING:
    # A runtime import would cycle because the solver imports these callback types.
    from latents.gfa.fitting.solvers.state import GFACAVISolverState


@dataclass(frozen=True, slots=True)
class GFACAVICallbackContext:
    """Provide solver information to a Group Factor Analysis callback.

    Parameters
    ----------
    observation_prior : BayesianGaussianObservationPrior
        Observation-model prior used by the fit.
    solver_state : GFACAVISolverState
        State after initialization or the most recently completed iteration.
    max_iterations : int
        Total iteration limit for the current solver invocation.

    Notes
    -----
    Fields cannot be reassigned, but tensor contents remain mutable. Callbacks
    should treat the context and its nested values as read-only.
    """

    observation_prior: BayesianGaussianObservationPrior
    solver_state: "GFACAVISolverState"
    max_iterations: int


class GFACAVICallback:
    """Define optional lifecycle hooks for GFA CAVI fitting.

    GFA is Group Factor Analysis. CAVI is coordinate ascent variational
    inference. One solver iteration comprises a complete pass through the CAVI
    coordinate updates.

    Subclasses may override any subset of the no-op methods. Hooks run in the
    order callbacks are supplied to the solver.
    """

    def on_fit_start(self, context: GFACAVICallbackContext) -> None:
        """Run after initialization or continuation has been validated."""

    def on_iteration_end(self, context: GFACAVICallbackContext) -> None:
        """Run after a complete solver iteration."""

    def on_fit_end(self, context: GFACAVICallbackContext) -> None:
        """Run after fitting reaches a terminal stopping condition."""

    def on_fit_interrupt(self, context: GFACAVICallbackContext) -> None:
        """Run after an interrupt with the latest completed iteration."""


def _invoke_callbacks(
    callbacks: Sequence[GFACAVICallback],
    method: Literal[
        "on_fit_start",
        "on_iteration_end",
        "on_fit_end",
        "on_fit_interrupt",
    ],
    context: GFACAVICallbackContext,
) -> None:
    """Invoke one lifecycle method in callback order."""
    for callback in callbacks:
        getattr(callback, method)(context)
