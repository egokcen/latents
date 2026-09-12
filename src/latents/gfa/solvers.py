"""Solvers for Group Factor Analysis."""

import math
from collections.abc import Sequence
from dataclasses import dataclass, replace
from typing import Literal

import torch

from latents.gfa._results import GFAFitHistory, GFAFitStatus
from latents.gfa.callbacks.base import (
    GFACAVICallback,
    GFACAVICallbackContext,
    _invoke_callbacks,
)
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


@dataclass(frozen=True, slots=True)
class GFACAVIConfiguration:
    """Record settings that govern a Group Factor Analysis solver trajectory.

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


def _make_solver_state(
    variational_state: GFAVariationalState,
    history: torch.Tensor,
    *,
    completed_iterations: int,
    stop_reason: Literal["interrupted", "converged", "max_iterations"] | None,
    elbo_decreased: bool,
    private_variance_floor_applied: bool,
    convergence_baseline: float,
    minimum_private_variance: torch.Tensor,
    configuration: GFACAVIConfiguration,
) -> GFACAVISolverState:
    """Construct solver state after initialization or a complete iteration."""
    return GFACAVISolverState(
        variational_state=variational_state,
        history=GFAFitHistory(elbo=history[: completed_iterations + 1]),
        status=GFAFitStatus(
            completed_iterations=completed_iterations,
            stop_reason=stop_reason,
            elbo_decreased=elbo_decreased,
            private_variance_floor_applied=private_variance_floor_applied,
        ),
        convergence_baseline=convergence_baseline,
        minimum_private_variance=minimum_private_variance,
        configuration=configuration,
    )


@dataclass(frozen=True, slots=True)
class CAVI:
    """Configure eager coordinate ascent variational inference for GFA.

    Parameters
    ----------
    max_iterations : int, default 1000
        Positive maximum number of complete solver iterations.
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
    updates remains available through the functional numerical functions.

    The first two iterations establish the convergence baseline. In later iterations,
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
        # Constructing the snapshot keeps solver and continuation validation aligned.
        _ = self.configuration

    @property
    def configuration(self) -> GFACAVIConfiguration:
        """Settings that govern updates and convergence decisions."""
        return GFACAVIConfiguration(
            relative_tolerance=self.relative_tolerance,
            absolute_tolerance=self.absolute_tolerance,
            minimum_private_variance_fraction=self.minimum_private_variance_fraction,
        )

    @torch.no_grad()
    def solve(
        self,
        observations: torch.Tensor,
        observation_prior: BayesianGaussianObservationPrior,
        *,
        generator: torch.Generator | None = None,
        initial: GFAVariationalState | None = None,
        resume: GFACAVISolverState | None = None,
        callbacks: Sequence[GFACAVICallback] = (),
    ) -> GFACAVISolverState:
        """Fit observations from an initialization, warm start, or continuation.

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
        resume : GFACAVISolverState or None, default None
            Solver state to continue. It may represent an active, interrupted,
            or iteration-limited run. Its history, convergence baseline,
            diagnostics, and effective variance bound are preserved. `resume`
            is mutually exclusive with `initial` and `generator`.
        callbacks : sequence of GFACAVICallback, default ()
            Lifecycle callbacks invoked in the supplied order.

        Returns
        -------
        GFACAVISolverState
            Detached final posteriors, objective history, and run diagnostics.

        Raises
        ------
        TypeError
            If inputs have incompatible types or fresh initialization lacks a
            generator, or if `callbacks` contains an incompatible object.
        ValueError
            If input dimensions, dtypes, devices, masks, data, or continuation
            settings are incompatible.
        FloatingPointError
            If the effective variance bound or any evaluated ELBO is non-finite.

        Notes
        -----
        Inputs are not mutated. An iteration becomes available to callbacks only
        after its posterior, ELBO, convergence baseline, and diagnostics have
        been updated successfully. Numerical failures propagate to the caller.
        No partial result is returned on failure.

        Seamless continuation requires the same observations, prior, and
        reproducibility environment as the original run. The current objective
        must exactly match the last recorded value before iteration resumes.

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
        if not isinstance(callbacks, Sequence):
            msg = "callbacks must be a sequence of GFACAVICallback objects."
            raise TypeError(msg)
        callback_sequence = tuple(callbacks)
        if not all(
            isinstance(callback, GFACAVICallback) for callback in callback_sequence
        ):
            msg = "callbacks must contain only GFACAVICallback objects."
            raise TypeError(msg)
        if not torch.isfinite(observations).all():
            msg = "observations must contain only finite values."
            raise ValueError(msg)
        if resume is not None and not isinstance(resume, GFACAVISolverState):
            msg = "resume must be a GFACAVISolverState."
            raise TypeError(msg)
        if resume is not None and (initial is not None or generator is not None):
            msg = "resume is mutually exclusive with initial and generator."
            raise ValueError(msg)

        configuration = self.configuration

        # A seamless continuation preserves solver policy and termination metadata.
        # A warm start, by contrast, uses only an initial variational posterior.
        if resume is not None:
            if resume.status.converged:
                msg = "A converged solver run cannot be continued."
                raise ValueError(msg)
            if self.max_iterations <= resume.status.completed_iterations:
                msg = (
                    "max_iterations must exceed the number of completed iterations "
                    "when continuing a solver run."
                )
                raise ValueError(msg)
            if configuration != resume.configuration:
                msg = "CAVI trajectory settings must remain unchanged when continuing."
                raise ValueError(msg)
            variational_state = resume.variational_state
        elif initial is None:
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

        # Evaluate every starting posterior through the same structural checks.
        # For continuation, this objective also identifies changed data or priors.
        current_elbo_tensor = gfa_elbo(
            observations, variational_state, observation_prior
        )
        # Loading topology is discrete and is checked separately from ELBO algebra.
        if not torch.equal(
            variational_state.observation_posterior.loading.loading_mask,
            observation_prior.loading_mask,
        ):
            msg = (
                "The variational state and observation_prior must have identical "
                "loading masks."
            )
            raise ValueError(msg)
        previous_elbo = current_elbo_tensor.item()
        if not math.isfinite(previous_elbo):
            msg = "Starting ELBO must be finite."
            raise FloatingPointError(msg)

        # Scale the fitting bound to each feature's variance. Machine epsilon
        # keeps the bound positive for constant observation dimensions.
        # minimum_private_variance: (observation_dim,)
        eps = torch.finfo(observations.dtype).eps
        expected_minimum_private_variance = (
            self.minimum_private_variance_fraction * observations.var(dim=0)
        ).clamp_min(eps)
        if not torch.isfinite(expected_minimum_private_variance).all():
            msg = "Minimum private variance must be finite."
            raise FloatingPointError(msg)

        # Fresh and warm-started runs establish new execution metadata. A resumed
        # run restores metadata from the most recently completed iteration.
        if resume is None:
            minimum_private_variance = expected_minimum_private_variance
            # Preallocation lets callback snapshots expose the completed prefix
            # without rebuilding the full history after every iteration.
            history = observations.new_empty(self.max_iterations + 1)
            history[0] = current_elbo_tensor
            baseline = previous_elbo
            elbo_decreased = False
            floor_reached = observations.new_zeros((), dtype=torch.bool)
            first_iteration = 1
        else:
            # The final history value must describe the recorded variational state.
            # Exact agreement is required by the same-environment resume contract.
            if resume.history.elbo.shape[0] != resume.status.completed_iterations + 1:
                msg = "The resumed history is inconsistent with its fit status."
                raise ValueError(msg)
            if previous_elbo != resume.history.elbo[-1].item():
                msg = (
                    "The resumed objective is incompatible with the current "
                    "observations or prior."
                )
                raise ValueError(msg)

            # The variance bound depends on the data, so agreement provides a
            # separate check before the saved bound is reused by later iterations.
            if not torch.equal(
                expected_minimum_private_variance, resume.minimum_private_variance
            ):
                msg = (
                    "The resumed private-variance bound is incompatible with the "
                    "current observations."
                )
                raise ValueError(msg)

            # Restore the metadata needed to reproduce the next iteration.
            minimum_private_variance = resume.minimum_private_variance
            history = observations.new_empty(self.max_iterations + 1)
            history[: resume.history.elbo.shape[0]] = resume.history.elbo
            baseline = resume.convergence_baseline
            elbo_decreased = resume.status.elbo_decreased
            floor_reached = observations.new_tensor(
                resume.status.private_variance_floor_applied, dtype=torch.bool
            )
            first_iteration = resume.status.completed_iterations + 1

        current_solver_state = _make_solver_state(
            variational_state,
            history,
            completed_iterations=first_iteration - 1,
            stop_reason=None,
            elbo_decreased=elbo_decreased,
            private_variance_floor_applied=bool(floor_reached),
            convergence_baseline=baseline,
            minimum_private_variance=minimum_private_variance,
            configuration=configuration,
        )
        context = GFACAVICallbackContext(
            observation_prior=observation_prior,
            solver_state=current_solver_state,
            max_iterations=self.max_iterations,
        )

        try:
            _invoke_callbacks(callback_sequence, "on_fit_start", context)
            for completed_iterations in range(first_iteration, self.max_iterations + 1):
                candidate_variational_state = gfa_cavi_step(
                    observations,
                    variational_state,
                    observation_prior,
                    minimum_private_variance=minimum_private_variance,
                )
                noise_posterior = (
                    candidate_variational_state.observation_posterior.noise_precision
                )
                candidate_floor_reached = floor_reached | torch.any(
                    noise_posterior.rate
                    <= noise_posterior.shape * minimum_private_variance
                )
                candidate_elbo = gfa_elbo(
                    observations, candidate_variational_state, observation_prior
                )
                current_elbo = candidate_elbo.item()
                if not math.isfinite(current_elbo):
                    msg = f"ELBO is non-finite after iteration {completed_iterations}."
                    raise FloatingPointError(msg)

                # Make the completed iteration visible only after all numerical
                # checks have passed. An interruption earlier retains the prior one.
                variational_state = candidate_variational_state
                history[completed_iterations] = candidate_elbo
                floor_reached = candidate_floor_reached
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

                if completed_iterations > 2 and converged:
                    stop_reason: Literal["converged", "max_iterations"] | None = (
                        "converged"
                    )
                elif completed_iterations == self.max_iterations:
                    stop_reason = "max_iterations"
                else:
                    stop_reason = None
                previous_elbo = current_elbo

                current_solver_state = _make_solver_state(
                    variational_state,
                    history,
                    completed_iterations=completed_iterations,
                    stop_reason=stop_reason,
                    elbo_decreased=elbo_decreased,
                    private_variance_floor_applied=bool(floor_reached),
                    convergence_baseline=baseline,
                    minimum_private_variance=minimum_private_variance,
                    configuration=configuration,
                )
                context = GFACAVICallbackContext(
                    observation_prior=observation_prior,
                    solver_state=current_solver_state,
                    max_iterations=self.max_iterations,
                )
                _invoke_callbacks(callback_sequence, "on_iteration_end", context)
                if stop_reason == "converged":
                    break

            _invoke_callbacks(callback_sequence, "on_fit_end", context)
            return current_solver_state

        except KeyboardInterrupt:
            interrupted_solver_state = replace(
                current_solver_state,
                status=replace(current_solver_state.status, stop_reason="interrupted"),
            )
            interrupt_context = GFACAVICallbackContext(
                observation_prior=observation_prior,
                solver_state=interrupted_solver_state,
                max_iterations=self.max_iterations,
            )
            _invoke_callbacks(callback_sequence, "on_fit_interrupt", interrupt_context)
            raise
