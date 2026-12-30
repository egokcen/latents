"""Coordinate ascent variational inference for group factor analysis."""

import math
from collections.abc import Sequence
from dataclasses import dataclass, replace
from functools import partial
from typing import Literal

import torch

from latents.gfa.callbacks.base import (
    GFACAVICallback,
    GFACAVICallbackContext,
    _invoke_callbacks,
)
from latents.gfa.fitting._variational_objective import variational_elbo
from latents.gfa.fitting._variational_parameters import (
    GFAVariationalParameters,
    extract_variational_parameters,
    reconstruct_variational_state,
)
from latents.gfa.fitting._variational_updates import cavi_parameter_step
from latents.gfa.fitting.initialization import initialize_gfa_variational_state
from latents.gfa.fitting.result import GFAFitHistory, GFAFitStatus
from latents.gfa.fitting.solvers.state import (
    GFACAVIConfiguration,
    GFACAVISolverState,
)
from latents.gfa.fitting.variational import GFAVariationalState
from latents.gfa.functional import gfa_elbo
from latents.observation.gaussian import BayesianGaussianObservationPrior

_ROUNDOFF_MULTIPLIER = 10.0


def _cavi_step_and_elbo(
    observations: torch.Tensor,
    parameters: GFAVariationalParameters,
    *,
    prior_ard_shape: torch.Tensor,
    prior_ard_rate: torch.Tensor,
    prior_offset_precision: torch.Tensor,
    prior_noise_precision_shape: torch.Tensor,
    prior_noise_precision_rate: torch.Tensor,
    group_dims: tuple[int, ...],
    loading_mask: torch.Tensor | None,
    minimum_private_variance: torch.Tensor,
) -> tuple[GFAVariationalParameters, torch.Tensor]:
    """Perform one CAVI update and evaluate its evidence lower bound.

    This pure tensor calculation is the shared eager and compiled execution
    boundary. Solver control flow, convergence checks, and callbacks remain
    outside it.
    """
    next_parameters = cavi_parameter_step(
        observations,
        parameters,
        prior_ard_shape=prior_ard_shape,
        prior_ard_rate=prior_ard_rate,
        prior_offset_precision=prior_offset_precision,
        prior_noise_precision_shape=prior_noise_precision_shape,
        prior_noise_precision_rate=prior_noise_precision_rate,
        group_dims=group_dims,
        loading_mask=loading_mask,
        minimum_private_variance=minimum_private_variance,
    )
    next_elbo = variational_elbo(
        observations,
        next_parameters,
        prior_ard_shape=prior_ard_shape,
        prior_ard_rate=prior_ard_rate,
        prior_offset_precision=prior_offset_precision,
        prior_noise_precision_shape=prior_noise_precision_shape,
        prior_noise_precision_rate=prior_noise_precision_rate,
        group_dims=group_dims,
        loading_mask=loading_mask,
    )
    return next_parameters, next_elbo


def _elbo_roundoff_allowance(first: float, second: float, epsilon: float) -> float:
    """Scale the rounding allowance to the ELBO magnitude and input precision."""
    return _ROUNDOFF_MULTIPLIER * epsilon * max(1.0, abs(first), abs(second))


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
    rounding_allowance = _elbo_roundoff_allowance(previous_elbo, current_elbo, epsilon)
    decreased = change < -rounding_allowance
    convergence_tolerance = absolute_tolerance + relative_tolerance * abs(
        previous_elbo - baseline
    )
    converged = not decreased and abs(change) <= convergence_tolerance
    return converged, decreased


def _make_solver_state(
    parameters: GFAVariationalParameters,
    history: GFAFitHistory,
    status: GFAFitStatus,
    *,
    observation_prior: BayesianGaussianObservationPrior,
    convergence_baseline: float,
    minimum_private_variance: torch.Tensor,
    configuration: GFACAVIConfiguration,
) -> GFACAVISolverState:
    """Reconstruct typed solver state for a return value or callback."""
    variational_state = reconstruct_variational_state(
        parameters,
        group_layout=observation_prior.group_layout,
        loading_mask=observation_prior.loading_mask,
    )
    return GFACAVISolverState(
        variational_state=variational_state,
        history=history,
        status=status,
        convergence_baseline=convergence_baseline,
        minimum_private_variance=minimum_private_variance,
        configuration=configuration,
    )


def _make_callback_context(
    observation_prior: BayesianGaussianObservationPrior,
    parameters: GFAVariationalParameters,
    history: GFAFitHistory,
    status: GFAFitStatus,
    *,
    convergence_baseline: float,
    minimum_private_variance: torch.Tensor,
    configuration: GFACAVIConfiguration,
    max_iterations: int,
) -> GFACAVICallbackContext:
    """Expose current progress and provide complete state only when requested."""
    # Bind the tensors and metadata for this lifecycle event. The complete
    # posterior objects are reconstructed only if a callback requests them.
    solver_state_factory = partial(
        _make_solver_state,
        parameters,
        history,
        status,
        observation_prior=observation_prior,
        convergence_baseline=convergence_baseline,
        minimum_private_variance=minimum_private_variance,
        configuration=configuration,
    )
    return GFACAVICallbackContext(
        observation_prior=observation_prior,
        history=history,
        status=status,
        configuration=configuration,
        convergence_baseline=convergence_baseline,
        max_iterations=max_iterations,
        _solver_state_factory=solver_state_factory,
    )


@dataclass(frozen=True, slots=True)
class CAVI:
    """Configure coordinate ascent variational inference for GFA.

    Parameters
    ----------
    max_iterations : int, default 10000
        Positive maximum number of complete solver iterations.
    relative_tolerance : float, default 1e-6
        Nonnegative tolerance relative to improvement since the baseline.
    absolute_tolerance : float, default 0.0
        Nonnegative tolerance in total evidence lower bound (ELBO) units.
    minimum_private_variance_fraction : float, default 1e-3
        Fraction of each marginal sample variance used as a private-variance
        bound. Must lie strictly between zero and one. The effective bound is
        at least the input dtype's machine epsilon.
    execution : {"eager", "compiled"}, default "eager"
        Execution mode for the numerical iteration. Compiled execution uses
        `torch.compile` and may benefit repeated iterations after its initial
        compilation cost.

    Raises
    ------
    TypeError
        If the iteration limit, tolerances, or execution mode have incompatible
        types.
    ValueError
        If settings fall outside their documented choices or finite ranges.

    Notes
    -----
    Group factor analysis (GFA) uses fixed latent dimensionality throughout.
    The solver runs under `torch.no_grad()`. To differentiate through individual
    updates, use :mod:`latents.gfa.functional`.

    Compiled execution covers one numerical iteration and its objective
    evaluation. Initialization, convergence checks, history, and callbacks
    remain eager.

    The first two iterations establish the convergence baseline. In later iterations,
    the relative tolerance scales with the accumulated improvement since that
    baseline. The absolute tolerance remains in ELBO units. Objective decreases
    larger than a dtype-scaled rounding allowance are recorded and do not count
    as convergence.
    """

    max_iterations: int = 10_000
    relative_tolerance: float = 1e-6
    absolute_tolerance: float = 0.0
    minimum_private_variance_fraction: float = 1e-3
    execution: Literal["eager", "compiled"] = "eager"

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
            execution=self.execution,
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
            Generator used for fresh initialization. `None` uses PyTorch's
            default generator for the observation device. Unused for a warm
            start.
        initial : GFAVariationalState or None, default None
            Compatible, proper variational posterior for this dataset. A warm
            start begins new history and a new convergence baseline.
        resume : GFACAVISolverState or None, default None
            Solver state from an active, interrupted, or iteration-limited run.
            Keep the original solver settings except for `max_iterations`, which
            limits the combined run and must exceed the number of completed
            iterations. `resume` is mutually exclusive with `initial` and
            `generator`.
        callbacks : sequence of GFACAVICallback, default ()
            Lifecycle callbacks invoked in the supplied order.

        Returns
        -------
        GFACAVISolverState
            Detached final posteriors, objective history, and run diagnostics.

        Raises
        ------
        TypeError
            If inputs have incompatible types or `callbacks` contains an
            incompatible object.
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
        reproducibility environment as the original run. The solver recomputes
        the ELBO and checks it against the last recorded value, allowing for
        floating-point roundoff. The next convergence check uses the recorded
        value.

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
            variational_state = initialize_gfa_variational_state(
                observations, observation_prior, generator=generator
            )
        else:
            if not isinstance(initial, GFAVariationalState):
                msg = "initial must be a GFAVariationalState."
                raise TypeError(msg)
            variational_state = initial

        # Evaluate every starting posterior through the same structural checks.
        # On continuation, the ELBO can help detect changes to the data or prior.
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
        parameters = extract_variational_parameters(variational_state)
        loading_mask = observation_prior.loading_mask
        # Resolve structural sparsity once at the solver boundary. An all-active
        # model can skip repeated masking inside every numerical iteration.
        kernel_loading_mask = None if loading_mask.all().item() else loading_mask
        starting_elbo = current_elbo_tensor.item()
        if not math.isfinite(starting_elbo):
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
            previous_elbo = starting_elbo
            baseline = starting_elbo
            elbo_decreased = False
            floor_reached = observations.new_zeros((), dtype=torch.bool)
            first_iteration = 1
        else:
            if resume.history.elbo.shape[0] != resume.status.completed_iterations + 1:
                msg = "The resumed history is inconsistent with its fit status."
                raise ValueError(msg)

            # Eager reevaluation can round differently from a compiled iteration.
            # Use the same allowance as for detecting decreases in either mode.
            recorded_elbo = resume.history.elbo[-1].item()
            allowance = _elbo_roundoff_allowance(starting_elbo, recorded_elbo, eps)
            if (
                not math.isfinite(recorded_elbo)
                or abs(starting_elbo - recorded_elbo) > allowance
            ):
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

            # Even a rounding difference could change the next stopping decision.
            previous_elbo = recorded_elbo
            minimum_private_variance = resume.minimum_private_variance
            history = observations.new_empty(self.max_iterations + 1)
            history[: resume.history.elbo.shape[0]] = resume.history.elbo
            baseline = resume.convergence_baseline
            elbo_decreased = resume.status.elbo_decreased
            floor_reached = observations.new_tensor(
                resume.status.private_variance_floor_applied, dtype=torch.bool
            )
            first_iteration = resume.status.completed_iterations + 1

        fit_history = GFAFitHistory(elbo=history[:first_iteration])
        status = GFAFitStatus(
            completed_iterations=first_iteration - 1,
            stop_reason=None,
            elbo_decreased=elbo_decreased,
            private_variance_floor_applied=bool(floor_reached),
        )
        context = _make_callback_context(
            observation_prior,
            parameters,
            fit_history,
            status,
            convergence_baseline=baseline,
            minimum_private_variance=minimum_private_variance,
            configuration=configuration,
            max_iterations=self.max_iterations,
        )
        step_and_elbo = (
            _cavi_step_and_elbo
            if self.execution == "eager"
            else torch.compile(_cavi_step_and_elbo, fullgraph=True)
        )
        try:
            _invoke_callbacks(callback_sequence, "on_fit_start", context)
            for completed_iterations in range(first_iteration, self.max_iterations + 1):
                next_parameters, next_elbo = step_and_elbo(
                    observations,
                    parameters,
                    prior_ard_shape=observation_prior.ard_shape,
                    prior_ard_rate=observation_prior.ard_rate,
                    prior_offset_precision=observation_prior.offset_precision,
                    prior_noise_precision_shape=(
                        observation_prior.noise_precision_shape
                    ),
                    prior_noise_precision_rate=observation_prior.noise_precision_rate,
                    group_dims=observation_prior.group_layout.dims,
                    loading_mask=kernel_loading_mask,
                    minimum_private_variance=minimum_private_variance,
                )
                next_floor_reached = floor_reached | torch.any(
                    next_parameters.noise_precision_rate
                    <= next_parameters.noise_precision_shape * minimum_private_variance
                )
                current_elbo = next_elbo.item()
                if not math.isfinite(current_elbo):
                    msg = f"ELBO is non-finite after iteration {completed_iterations}."
                    raise FloatingPointError(msg)

                # Make the completed iteration visible only after all numerical
                # checks have passed. An interruption earlier retains the prior one.
                history[completed_iterations] = next_elbo
                floor_reached = next_floor_reached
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

                next_history = GFAFitHistory(elbo=history[: completed_iterations + 1])
                next_status = GFAFitStatus(
                    completed_iterations=completed_iterations,
                    stop_reason=stop_reason,
                    elbo_decreased=elbo_decreased,
                    private_variance_floor_applied=bool(floor_reached),
                )
                next_context = _make_callback_context(
                    observation_prior,
                    next_parameters,
                    next_history,
                    next_status,
                    convergence_baseline=baseline,
                    minimum_private_variance=minimum_private_variance,
                    configuration=configuration,
                    max_iterations=self.max_iterations,
                )
                # Publish the new parameters and metadata together only after
                # the numerical iteration and its checks have completed.
                parameters, context = next_parameters, next_context
                _invoke_callbacks(callback_sequence, "on_iteration_end", context)
                if stop_reason == "converged":
                    break

            _invoke_callbacks(callback_sequence, "on_fit_end", context)
            return context.solver_state

        except KeyboardInterrupt:
            interrupted_status = replace(context.status, stop_reason="interrupted")
            interrupt_context = _make_callback_context(
                observation_prior,
                parameters,
                context.history,
                interrupted_status,
                convergence_baseline=context.convergence_baseline,
                minimum_private_variance=minimum_private_variance,
                configuration=configuration,
                max_iterations=self.max_iterations,
            )
            _invoke_callbacks(callback_sequence, "on_fit_interrupt", interrupt_context)
            raise
