"""Checkpoint callback for group factor analysis solvers."""

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

from latents.gfa.callbacks.base import GFACAVICallback, GFACAVICallbackContext
from latents.gfa.fitting.checkpoint import GFACAVICheckpoint


@dataclass(eq=False)
class CheckpointCallback(GFACAVICallback):
    """Save group factor analysis checkpoints during fitting.

    Parameters
    ----------
    directory : str or PathLike
        Directory in which to save checkpoint files. Missing parent
        directories are created during construction.
    every_n_iterations : int, default 5000
        Save after each positive multiple of this iteration interval. Set to
        zero to disable periodic checkpoints.
    save_at_start : bool, default True
        Whether to save after initialization or continuation is validated.
    save_at_end : bool, default True
        Whether to save after normal solver termination.
    save_on_interrupt : bool, default True
        Whether to save after a keyboard interrupt.
    max_periodic_checkpoints : int, default 3
        Maximum number of periodic checkpoints retained per call to the solver.
        The count starts over when resuming a fit. Set to zero to retain all
        periodic checkpoints.
    prefix : str or None, default None
        Optional filename prefix. Path separators are not allowed.

    Raises
    ------
    TypeError
        If an option has an incompatible type.
    ValueError
        If an integer option is negative or `prefix` is empty or contains a
        path separator.

    Notes
    -----
    Filenames identify the lifecycle event and the number of completed
    iterations, for example
    `checkpoint_periodic_iteration_00000100.safetensors`. A user prefix is
    placed before `checkpoint`. Checkpoint metadata remains authoritative for
    the solver status.
    """

    directory: str | os.PathLike[str]
    every_n_iterations: int = 5000
    save_at_start: bool = True
    save_at_end: bool = True
    save_on_interrupt: bool = True
    max_periodic_checkpoints: int = 3
    prefix: str | None = None
    _periodic_paths: list[Path] = field(default_factory=list, init=False, repr=False)

    def __post_init__(self) -> None:
        self.directory = Path(self.directory)
        for name in ("every_n_iterations", "max_periodic_checkpoints"):
            value = getattr(self, name)
            if type(value) is not int:
                msg = f"{name} must be an integer."
                raise TypeError(msg)
            if value < 0:
                msg = f"{name} must be nonnegative."
                raise ValueError(msg)
        for name in ("save_at_start", "save_at_end", "save_on_interrupt"):
            if type(getattr(self, name)) is not bool:
                msg = f"{name} must be a Boolean."
                raise TypeError(msg)
        if self.prefix is not None:
            if not isinstance(self.prefix, str):
                msg = "prefix must be a string or None."
                raise TypeError(msg)
            if not self.prefix or "/" in self.prefix or "\\" in self.prefix:
                msg = "prefix must be nonempty and cannot contain path separators."
                raise ValueError(msg)

        self.directory.mkdir(parents=True, exist_ok=True)

    def on_fit_start(self, context: GFACAVICallbackContext) -> None:
        """Optionally save at the start of a solver invocation."""
        # Retention applies independently to each solver invocation, including
        # continuation from a checkpoint.
        self._periodic_paths.clear()
        if self.save_at_start:
            self._save(context, "start")

    def on_iteration_end(self, context: GFACAVICallbackContext) -> None:
        """Optionally save and retain a periodic checkpoint."""
        completed_iterations = context.status.completed_iterations
        if (
            self.every_n_iterations == 0
            or completed_iterations % self.every_n_iterations != 0
        ):
            return

        path = self._save(context, "periodic")
        self._periodic_paths.append(path)
        self._prune_periodic_checkpoints()

    def on_fit_end(self, context: GFACAVICallbackContext) -> None:
        """Optionally save after normal solver termination."""
        if self.save_at_end:
            self._save(context, "final")

    def on_fit_interrupt(self, context: GFACAVICallbackContext) -> None:
        """Optionally save after a keyboard interrupt."""
        if self.save_on_interrupt:
            self._save(context, "interrupted")

    def _save(
        self,
        context: GFACAVICallbackContext,
        kind: Literal["start", "periodic", "final", "interrupted"],
    ) -> Path:
        """Save one checkpoint and return its path."""
        completed_iterations = context.status.completed_iterations
        prefix = "" if self.prefix is None else f"{self.prefix}_"
        filename = (
            f"{prefix}checkpoint_{kind}_iteration_"
            f"{completed_iterations:08d}.safetensors"
        )
        path = Path(self.directory) / filename
        checkpoint = GFACAVICheckpoint(
            observation_prior=context.observation_prior,
            solver_state=context.solver_state,
        )
        checkpoint.save(path)
        return path

    def _prune_periodic_checkpoints(self) -> None:
        """Remove the oldest periodic files beyond the retention limit."""
        if self.max_periodic_checkpoints == 0:
            return
        while len(self._periodic_paths) > self.max_periodic_checkpoints:
            self._periodic_paths.pop(0).unlink()
