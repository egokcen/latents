"""Solvers for Group Factor Analysis."""

import math
from dataclasses import dataclass
from typing import Literal

import torch

from latents.gfa.functional import gfa_cavi_step, gfa_elbo
from latents.gfa.initialization import initialize_gfa_variational_state
from latents.gfa.variational import GFAVariationalState
from latents.observation.gaussian import BayesianGaussianObservationPrior

_ROUNDOFF_MULTIPLIER = 10.0


def _convergence_status(
    current_elbo: float,
    previous_elbo: float,
    baseline: float,
    *,
    absolute_tolerance: float,
    relative_tolerance: float,
    epsilon: float,
) -> tuple[bool, bool]:
    """Return convergence and material-decrease decisions for one ELBO change."""
    change = current_elbo - previous_elbo
    # Small negative changes can arise from floating-point roundoff even when
    # coordinate ascent is mathematically monotone.
    rounding_allowance = (
        _ROUNDOFF_MULTIPLIER * epsilon * max(1.0, abs(previous_elbo), abs(current_elbo))
    )
    decreased = change < -rounding_allowance
    convergence_tolerance = absolute_tolerance + relative_tolerance * abs(
        previous_elbo - baseline
    )
    converged = not decreased and abs(change) <= convergence_tolerance
    return converged, decreased


@dataclass(frozen=True, slots=True, eq=False)
class GFACAVISolverState:
    """Describe a completed Group Factor Analysis solver run.

    Parameters
    ----------
    variational_state : GFAVariationalState
        Last completed coordinate cycle.
    elbo_history : Tensor of float, shape (completed_iterations + 1,)
        Evidence lower bound (ELBO), including the initial value at index zero.
        Stored on the input device with the input dtype and no gradient graph.
    completed_iterations : int
        Number of completed cycles in this run.
    convergence_baseline : float
        ELBO after the second cycle, or the latest cycle if only one completed.
    minimum_private_variance : Tensor of float, shape (observation_dim,)
        Effective bound on reciprocal mean noise precision used during the run.
    stop_reason : {"converged", "max_iterations"}
        Reason the solver stopped.
    elbo_decreased : bool
        Whether any cycle decreased the ELBO beyond numerical tolerance.
    private_variance_floor_applied : bool
        Whether any completed cycle reached the private-variance bound. Exact
        equality without clipping also counts as reaching the bound.

    Notes
    -----
    Fields cannot be reassigned, but tensor contents remain mutable. Treat them
    as read-only.
    """

    variational_state: GFAVariationalState
    elbo_history: torch.Tensor
    completed_iterations: int
    convergence_baseline: float
    minimum_private_variance: torch.Tensor
    stop_reason: Literal["converged", "max_iterations"]
    elbo_decreased: bool
    private_variance_floor_applied: bool

    @property
    def converged(self) -> bool:
        """Whether the run met its objective convergence criterion."""
        return self.stop_reason == "converged"


@dataclass(frozen=True, slots=True)
class CAVI:
    """Configure eager coordinate ascent variational inference for GFA.

    Parameters
    ----------
    max_iterations : int, default 1000
        Positive maximum number of complete coordinate cycles.
    relative_tolerance : float, default 1e-6
        Nonnegative tolerance relative to improvement since the baseline.
    absolute_tolerance : float, default 0.0
        Nonnegative tolerance in total evidence lower bound units.
    minimum_private_variance_fraction : float, default 1e-3
        Fraction of each marginal sample variance used as a private-variance
        bound. Must lie strictly between zero and one. The effective bound is
        at least the input dtype's machine epsilon.

    Raises
    ------
    TypeError
        If the iteration limit is not an integer or a tolerance is not a float.
    ValueError
        If settings fall outside their documented finite ranges.

    Notes
    -----
    Group Factor Analysis (GFA) uses fixed latent dimensionality throughout.
    The solver runs under `torch.no_grad()`. Differentiation through coordinate
    cycles remains available through the functional numerical updates.

    The first two cycles establish the convergence baseline. In later cycles,
    the relative tolerance scales with the accumulated improvement since that
    baseline. The absolute tolerance remains in ELBO units. Objective decreases
    larger than a dtype-scaled rounding allowance are recorded and do not count
    as convergence.
    """

    max_iterations: int = 1000
    relative_tolerance: float = 1e-6
    absolute_tolerance: float = 0.0
    minimum_private_variance_fraction: float = 1e-3

    def __post_init__(self) -> None:
        if type(self.max_iterations) is not int:
            msg = "max_iterations must be an integer."
            raise TypeError(msg)
        if self.max_iterations < 1:
            msg = "max_iterations must be positive."
            raise ValueError(msg)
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

    @torch.no_grad()
    def solve(
        self,
        observations: torch.Tensor,
        observation_prior: BayesianGaussianObservationPrior,
        *,
        generator: torch.Generator | None = None,
        initial: GFAVariationalState | None = None,
    ) -> GFACAVISolverState:
        """Fit observations from a fresh initialization or explicit warm start.

        Parameters
        ----------
        observations : Tensor of float, shape (n_samples, observation_dim)
            Finite observations with at least two samples.
        observation_prior : BayesianGaussianObservationPrior
            Prior compatible with the observations and any initial posterior.
            Prior values must satisfy their documented mathematical constraints.
        generator : torch.Generator or None, default None
            Required for fresh initialization. Unused for a warm start.
        initial : GFAVariationalState or None, default None
            Compatible, proper variational posterior for this dataset. A warm
            start begins new history and a new convergence baseline.

        Returns
        -------
        GFACAVISolverState
            Detached final posteriors, objective history, and run diagnostics.

        Raises
        ------
        TypeError
            If inputs have incompatible types or fresh initialization lacks a
            generator.
        ValueError
            If input dimensions, dtypes, devices, masks, or data are incompatible.
        FloatingPointError
            If the effective variance bound or any evaluated ELBO is non-finite.

        Notes
        -----
        Inputs are not mutated. A cycle is committed only after its updated
        posterior and ELBO have been computed successfully. Numerical failures
        propagate to the caller. No partial result is returned on failure.
        Scalar convergence checks synchronize accelerator execution once per
        objective evaluation. History remains on the input device.
        """
        if not isinstance(observations, torch.Tensor):
            msg = "observations must be a torch.Tensor."
            raise TypeError(msg)
        if not torch.is_floating_point(observations):
            msg = "observations must be a floating-point tensor."
            raise TypeError(msg)
        if observations.ndim != 2 or observations.shape[0] < 2:
            msg = "observations must be a matrix with at least two samples."
            raise ValueError(msg)
        if not isinstance(observation_prior, BayesianGaussianObservationPrior):
            msg = "observation_prior must be a BayesianGaussianObservationPrior."
            raise TypeError(msg)
        if not torch.isfinite(observations).all():
            msg = "observations must contain only finite values."
            raise ValueError(msg)
        if initial is None:
            if not isinstance(generator, torch.Generator):
                msg = "Fresh initialization requires a torch.Generator."
                raise TypeError(msg)
            variational_state = initialize_gfa_variational_state(
                observations, observation_prior, generator=generator
            )
        else:
            if not isinstance(initial, GFAVariationalState):
                msg = "initial must be a GFAVariationalState."
                raise TypeError(msg)
            variational_state = initial

        # ELBO validation checks all shared dimensions, dtypes, and devices.
        # Compare topology once here, outside the repeated numerical kernels.
        initial_elbo = gfa_elbo(observations, variational_state, observation_prior)
        if not torch.equal(
            variational_state.observation_posterior.loading.loading_mask,
            observation_prior.loading_mask,
        ):
            msg = "initial and observation_prior must have identical loading masks."
            raise ValueError(msg)
        previous_elbo = initial_elbo.item()
        if not math.isfinite(previous_elbo):
            msg = "Initial ELBO must be finite."
            raise FloatingPointError(msg)

        # Scale the fitting bound to each feature's variance. Machine epsilon
        # keeps the bound positive for constant observation dimensions.
        # minimum_private_variance: (observation_dim,)
        eps = torch.finfo(observations.dtype).eps
        minimum_private_variance = (
            self.minimum_private_variance_fraction * observations.var(dim=0)
        ).clamp_min(eps)
        if not torch.isfinite(minimum_private_variance).all():
            msg = "Minimum private variance must be finite."
            raise FloatingPointError(msg)

        history = [initial_elbo]
        baseline = previous_elbo
        elbo_decreased = False
        # Accumulate this diagnostic on device and convert only at return.
        floor_reached = observations.new_zeros((), dtype=torch.bool)
        stop_reason: Literal["converged", "max_iterations"] = "max_iterations"
        for completed_iterations in range(1, self.max_iterations + 1):
            candidate_variational_state = gfa_cavi_step(
                observations,
                variational_state,
                observation_prior,
                minimum_private_variance=minimum_private_variance,
            )
            candidate_elbo = gfa_elbo(
                observations, candidate_variational_state, observation_prior
            )
            current_elbo = candidate_elbo.item()
            if not math.isfinite(current_elbo):
                msg = f"ELBO is non-finite after cycle {completed_iterations}."
                raise FloatingPointError(msg)

            variational_state = candidate_variational_state
            history.append(candidate_elbo)
            noise_posterior = variational_state.observation_posterior.noise_precision
            floor_reached = floor_reached | torch.any(
                noise_posterior.rate <= noise_posterior.shape * minimum_private_variance
            )
            converged, decreased = _convergence_status(
                current_elbo,
                previous_elbo,
                baseline,
                absolute_tolerance=self.absolute_tolerance,
                relative_tolerance=self.relative_tolerance,
                epsilon=eps,
            )
            elbo_decreased = elbo_decreased or decreased
            if completed_iterations <= 2:
                baseline = current_elbo
            elif converged:
                stop_reason = "converged"
                break
            previous_elbo = current_elbo

        return GFACAVISolverState(
            variational_state=variational_state,
            elbo_history=torch.stack(history),
            completed_iterations=completed_iterations,
            convergence_baseline=baseline,
            minimum_private_variance=minimum_private_variance,
            stop_reason=stop_reason,
            elbo_decreased=elbo_decreased,
            private_variance_floor_applied=bool(floor_reached),
        )
