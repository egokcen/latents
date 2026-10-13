"""Progress-bar callback for group factor analysis solvers."""

from dataclasses import dataclass, field

from tqdm.auto import tqdm

from latents.gfa.callbacks.base import GFACAVICallback, GFACAVICallbackContext


@dataclass(eq=False)
class ProgressCallback(GFACAVICallback):
    """Display group factor analysis solver progress with tqdm.

    Parameters
    ----------
    description : str, default "Fitting GFA"
        Description shown before the progress bar.

    Raises
    ------
    TypeError
        If `description` is not a string.

    Notes
    -----
    The display reports the evidence lower bound (ELBO), its change after the
    two-iteration convergence warmup, and the effective convergence tolerance.
    The normalized `|Δ|/tol` value is at most one when the magnitude part of
    the convergence criterion is satisfied.

    ELBO values have already been read by the solver for convergence decisions
    before callback invocation. Formatting them does not evaluate the objective
    again.

    Examples
    --------
    >>> from latents.gfa.callbacks.progress import ProgressCallback
    >>> callback = ProgressCallback(description="Fitting experiment")
    """

    description: str = "Fitting GFA"
    _progress_bar: tqdm | None = field(default=None, init=False, repr=False)
    _completed_iterations: int = field(default=0, init=False, repr=False)

    def __post_init__(self) -> None:
        if not isinstance(self.description, str):
            msg = "description must be a string."
            raise TypeError(msg)

    def on_fit_start(self, context: GFACAVICallbackContext) -> None:
        """Create a progress bar at the current completed iteration."""
        self._close()
        completed_iterations = context.solver_state.status.completed_iterations
        self._completed_iterations = completed_iterations
        self._progress_bar = tqdm(
            total=context.max_iterations,
            initial=completed_iterations,
            desc=self.description,
        )
        self._set_postfix(context)

    def on_iteration_end(self, context: GFACAVICallbackContext) -> None:
        """Advance the bar and display the latest convergence quantities."""
        self._advance(context)

    def on_fit_end(self, _context: GFACAVICallbackContext) -> None:
        """Close the progress bar after normal solver termination."""
        self._close()

    def on_fit_interrupt(self, context: GFACAVICallbackContext) -> None:
        """Advance to the latest completed iteration and close the bar."""
        # An earlier callback may have interrupted before this callback observed
        # the completed iteration through on_iteration_end.
        self._advance(context)
        self._close()

    def _advance(self, context: GFACAVICallbackContext) -> None:
        """Advance to the completed iteration in `context`."""
        if self._progress_bar is None:
            return
        completed_iterations = context.solver_state.status.completed_iterations
        increment = completed_iterations - self._completed_iterations
        if increment > 0:
            self._progress_bar.update(increment)
            self._completed_iterations = completed_iterations
        self._set_postfix(context)

    def _set_postfix(self, context: GFACAVICallbackContext) -> None:
        """Display the current objective and convergence scale."""
        if self._progress_bar is None:
            return
        solver_state = context.solver_state
        completed_iterations = solver_state.status.completed_iterations
        history = solver_state.history.elbo
        current_elbo = history[-1].item()
        postfix = {"ELBO": f"{current_elbo:.2e}"}

        if completed_iterations <= 2:
            postfix["convergence"] = f"warmup {completed_iterations}/2"
        else:
            previous_elbo = history[-2].item()
            change = current_elbo - previous_elbo
            configuration = solver_state.configuration
            tolerance = configuration.absolute_tolerance + (
                configuration.relative_tolerance
                * abs(previous_elbo - solver_state.convergence_baseline)
            )
            postfix["Δ"] = f"{change:.2e}"
            postfix["tol"] = f"{tolerance:.2e}"
            postfix["|Δ|/tol"] = (
                f"{abs(change) / tolerance:.2g}" if tolerance > 0 else "n/a"
            )

        self._progress_bar.set_postfix(postfix)

    def _close(self) -> None:
        """Close and release the current progress bar, if any."""
        if self._progress_bar is not None:
            self._progress_bar.close()
            self._progress_bar = None
