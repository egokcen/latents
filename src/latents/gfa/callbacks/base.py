"""Base callback interfaces for group factor analysis solvers."""

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from functools import cached_property
from typing import TYPE_CHECKING, Literal

from latents.gfa.fitting.result import GFAFitHistory, GFAFitStatus
from latents.observation.gaussian import BayesianGaussianObservationPrior

if TYPE_CHECKING:
    # A runtime import would cycle because the solver imports these callback types.
    from latents.gfa.fitting.solvers.state import (
        GFACAVIConfiguration,
        GFACAVISolverState,
    )


@dataclass(frozen=True, eq=False)
class GFACAVICallbackContext:
    """Provide solver information to a group factor analysis callback.

    Parameters
    ----------
    observation_prior : BayesianGaussianObservationPrior
        Observation-model prior used by the fit.
    history : GFAFitHistory
        Evidence lower bound at initialization and after each completed
        iteration.
    status : GFAFitStatus
        Current progress, termination, and numerical diagnostics.
    configuration : GFACAVIConfiguration
        Settings that govern updates and convergence decisions.
    convergence_baseline : float
        Evidence lower bound used to scale the relative convergence tolerance.
    max_iterations : int
        Total iteration limit for the current solver invocation.

    Notes
    -----
    The solver passes a context to each callback. Access `context.solver_state`
    to retrieve the complete :class:`~latents.gfa.fitting.solvers.GFACAVISolverState`.
    The solver constructs it on first access and reuses it for all callbacks
    handling the same event.

    Fields cannot be reassigned, but tensor contents remain mutable. Callbacks
    should treat the context and its nested values as read-only.
    """

    observation_prior: BayesianGaussianObservationPrior
    history: GFAFitHistory
    status: GFAFitStatus
    configuration: "GFACAVIConfiguration"
    convergence_baseline: float
    max_iterations: int
    # This callable is internal reconstruction machinery. Omitting it from
    # reprs keeps context displays focused on callback-facing data.
    _solver_state_factory: Callable[[], "GFACAVISolverState"] = field(repr=False)

    @cached_property
    def solver_state(self) -> "GFACAVISolverState":
        """Complete solver state after initialization or a completed iteration."""
        return self._solver_state_factory()


class GFACAVICallback:
    """Define optional lifecycle hooks for GFA CAVI fitting.

    GFA is group factor analysis. CAVI is coordinate ascent variational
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
        """Run after a keyboard interrupt with the last complete solver state."""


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
