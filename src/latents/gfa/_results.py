"""Fit results for Group Factor Analysis."""

from dataclasses import dataclass
from typing import Literal

import torch

from latents.state import StaticLatentPosterior


@dataclass(frozen=True, slots=True, eq=False)
class GFAFitHistory:
    """Store the objective history of a Group Factor Analysis (GFA) fit.

    Parameters
    ----------
    elbo : Tensor of float, shape (n_evaluations,)
        Evidence lower bound (ELBO) before fitting and after each completed
        solver iteration.

    Raises
    ------
    TypeError
        If `elbo` is not a floating-point tensor.
    ValueError
        If `elbo` is not a nonempty vector.
    """

    elbo: torch.Tensor

    def __post_init__(self) -> None:
        if not isinstance(self.elbo, torch.Tensor):
            msg = "elbo must be a torch.Tensor."
            raise TypeError(msg)
        if not torch.is_floating_point(self.elbo):
            msg = "elbo must be a floating-point tensor."
            raise TypeError(msg)
        if self.elbo.ndim != 1 or self.elbo.shape[0] == 0:
            msg = "elbo must be a nonempty vector."
            raise ValueError(msg)


@dataclass(frozen=True, slots=True)
class GFAFitStatus:
    """Describe the progress and termination of a Group Factor Analysis fit.

    Parameters
    ----------
    completed_iterations : int
        Nonnegative number of completed solver iterations.
    stop_reason : {None, "interrupted", "converged", "max_iterations"}
        Reason the fit stopped, if fitting has stopped. `None` identifies an
        active snapshot taken at a completed-iteration boundary.
    elbo_decreased : bool
        Whether any iteration decreased the evidence lower bound beyond
        numerical tolerance.
    private_variance_floor_applied : bool
        Whether any iteration reached the configured private-variance bound.

    Raises
    ------
    TypeError
        If a field has an incompatible type.
    ValueError
        If `completed_iterations` is negative or `stop_reason` is invalid.
    """

    completed_iterations: int
    stop_reason: Literal["interrupted", "converged", "max_iterations"] | None
    elbo_decreased: bool
    private_variance_floor_applied: bool

    def __post_init__(self) -> None:
        if type(self.completed_iterations) is not int:
            msg = "completed_iterations must be an integer."
            raise TypeError(msg)
        if self.completed_iterations < 0:
            msg = "completed_iterations must be nonnegative."
            raise ValueError(msg)
        if self.stop_reason is not None and not isinstance(self.stop_reason, str):
            msg = "stop_reason must be a string or None."
            raise TypeError(msg)
        if self.stop_reason not in (None, "interrupted", "converged", "max_iterations"):
            msg = (
                'stop_reason must be None, "interrupted", "converged", '
                'or "max_iterations".'
            )
            raise ValueError(msg)
        for name in ("elbo_decreased", "private_variance_floor_applied"):
            if type(getattr(self, name)) is not bool:
                msg = f"{name} must be a Boolean."
                raise TypeError(msg)

    @property
    def converged(self) -> bool:
        """Whether the fit met its objective convergence criterion."""
        return self.stop_reason == "converged"


@dataclass(frozen=True, slots=True, eq=False)
class GFAFitResult:
    """Store user-facing outputs of a Group Factor Analysis (GFA) fit.

    Parameters
    ----------
    history : GFAFitHistory
        Objective values recorded during fitting.
    status : GFAFitStatus
        Stopping reason and numerical diagnostics.
    training_posterior : StaticLatentPosterior
        Posterior over the training observations' latent variables.

    Raises
    ------
    TypeError
        If a field has an incompatible type.
    ValueError
        If the status describes an active fit, or the history length, dtype, or
        device is inconsistent with the fit.

    Notes
    -----
    The fitted observation posterior belongs to the model. This result stores
    only the data-specific latent posterior and fit diagnostics.
    """

    history: GFAFitHistory
    status: GFAFitStatus
    training_posterior: StaticLatentPosterior

    def __post_init__(self) -> None:
        if not isinstance(self.history, GFAFitHistory):
            msg = "history must be a GFAFitHistory."
            raise TypeError(msg)
        if not isinstance(self.status, GFAFitStatus):
            msg = "status must be a GFAFitStatus."
            raise TypeError(msg)
        if not isinstance(self.training_posterior, StaticLatentPosterior):
            msg = "training_posterior must be a StaticLatentPosterior."
            raise TypeError(msg)
        if self.status.stop_reason is None:
            msg = "status must describe a stopped fit."
            raise ValueError(msg)
        if self.history.elbo.shape[0] != self.status.completed_iterations + 1:
            msg = "history must contain one initial and one value per iteration."
            raise ValueError(msg)
        if self.history.elbo.dtype != self.training_posterior.mean.dtype:
            msg = "history and training_posterior must have identical dtypes."
            raise ValueError(msg)
        if self.history.elbo.device != self.training_posterior.mean.device:
            msg = "history and training_posterior must be on the same device."
            raise ValueError(msg)
