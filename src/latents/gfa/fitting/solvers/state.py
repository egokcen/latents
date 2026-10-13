"""Execution-state value objects for group factor analysis solvers."""

import math
from dataclasses import dataclass

import torch

from latents.gfa.fitting.result import GFAFitHistory, GFAFitStatus
from latents.gfa.fitting.variational import GFAVariationalState


@dataclass(frozen=True, slots=True)
class GFACAVIConfiguration:
    """Record settings that govern a group factor analysis solver trajectory.

    Parameters
    ----------
    relative_tolerance : float
        Nonnegative tolerance relative to improvement since the baseline.
    absolute_tolerance : float
        Nonnegative tolerance in total evidence lower bound units.
    minimum_private_variance_fraction : float
        Fraction of each marginal sample variance used as a private-variance
        bound. Must lie strictly between zero and one.

    Raises
    ------
    TypeError
        If a setting is not a float.
    ValueError
        If a setting falls outside its documented finite range.

    Notes
    -----
    `max_iterations` is omitted because it limits execution rather than changing
    the coordinate updates. During continuation, `max_iterations` is the total
    iteration limit for the combined run and must exceed the number already
    completed.
    """

    relative_tolerance: float
    absolute_tolerance: float
    minimum_private_variance_fraction: float

    def __post_init__(self) -> None:
        for name in (
            "relative_tolerance",
            "absolute_tolerance",
            "minimum_private_variance_fraction",
        ):
            value = getattr(self, name)
            if type(value) is not float:
                msg = f"{name} must be a float."
                raise TypeError(msg)
            if not math.isfinite(value) or value < 0:
                msg = f"{name} must be finite and nonnegative."
                raise ValueError(msg)
        if not 0 < self.minimum_private_variance_fraction < 1:
            msg = "minimum_private_variance_fraction must lie between zero and one."
            raise ValueError(msg)


@dataclass(frozen=True, slots=True, eq=False)
class GFACAVISolverState:
    """Describe GFA solver state after initialization or an iteration.

    Parameters
    ----------
    variational_state : GFAVariationalState
        Variational posterior after the most recently completed iteration.
    history : GFAFitHistory
        Evidence lower bound (ELBO) values from the initial variational state
        and each completed iteration.
    status : GFAFitStatus
        Progress, termination, and numerical diagnostics.
    convergence_baseline : float
        ELBO after the second iteration, or the latest value if fewer than two
        iterations have completed.
    minimum_private_variance : Tensor of float, shape (observation_dim,)
        Effective bound on reciprocal mean noise precision used during the run.
    configuration : GFACAVIConfiguration
        Settings that must remain fixed for a seamless continuation.

    Notes
    -----
    Fields cannot be reassigned, but tensor contents remain mutable. Treat them
    as read-only.
    """

    variational_state: GFAVariationalState
    history: GFAFitHistory
    status: GFAFitStatus
    convergence_baseline: float
    minimum_private_variance: torch.Tensor
    configuration: GFACAVIConfiguration
