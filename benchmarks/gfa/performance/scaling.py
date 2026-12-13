"""Measure how numerical group factor analysis iterations scale with problem size."""

import math
from collections.abc import Callable
from dataclasses import asdict
from datetime import UTC, datetime
from functools import partial
from statistics import median, quantiles
from time import perf_counter

import torch

from benchmarks._common.provenance import (
    collect_environment_provenance,
    collect_source_provenance,
)
from benchmarks._common.validation import validate_positive_integer
from benchmarks.gfa.performance.design import ScalingCase, ScalingDesign, scaling_cases
from benchmarks.gfa.performance.workloads import simulate_observations
from latents.data import GroupLayout
from latents.gfa import GFAModel
from latents.gfa.fitting._variational_parameters import (
    GFAVariationalParameters,
    extract_variational_parameters,
)
from latents.gfa.fitting.initialization import initialize_gfa_variational_state
from latents.gfa.fitting.solvers import CAVI
from latents.gfa.fitting.solvers.cavi import _cavi_step_and_elbo
from latents.observation.gaussian import BayesianGaussianObservationPrior

_NUM_THREADS = 1
_NumericalIteration = Callable[
    [GFAVariationalParameters], tuple[GFAVariationalParameters, torch.Tensor]
]


@torch.no_grad()
def run_scaling_study(
    design: ScalingDesign,
    *,
    n_iterations: int = 100,
    n_blocks: int = 5,
) -> dict[str, object]:
    """Measure numerical iteration time on one central processing unit thread.

    Parameters
    ----------
    design : ScalingDesign
        Workload dimensions and seeds for simulation and initialization.
    n_iterations : int, default 100
        Positive number of numerical iterations per block.
    n_blocks : int, default 5
        Number of measured blocks per case, at least two. Each case also
        runs one untimed warm-up block.

    Returns
    -------
    dict of str to object
        JSON-compatible study settings, provenance, and per-case timings.

    Raises
    ------
    TypeError
        If the iteration or block count is not an integer.
    ValueError
        If the iteration or block count is too small.
    FloatingPointError
        If the final objective of a measured block is non-finite.

    Notes
    -----
    Each iteration includes the parameter updates and the evidence lower bound
    (ELBO) calculation used by the coordinate ascent variational inference
    (CAVI) solver. The timer covers only this numerical work and the Python
    loop. Each block starts from the same prepared variational parameters.
    """
    validate_positive_integer("n_iterations", n_iterations)
    validate_positive_integer("n_blocks", n_blocks)
    if n_blocks < 2:
        msg = "n_blocks must be at least two."
        raise ValueError(msg)

    created_at = datetime.now(UTC).isoformat()
    cases = scaling_cases(design)
    observation_cases = [
        case for case in cases if case.sweep in ("baseline", "observation_dim")
    ]
    # One simulation covers both data-size sweeps. Keep the baseline grouping
    # so that a smaller feature set can select the leading columns in each group.
    widest_case = max(observation_cases, key=lambda case: case.workload.observation_dim)
    source_layout = GroupLayout(widest_case.workload.group_dims)
    n_source_samples = max(case.workload.n_samples for case in cases)
    private_variance_fraction = CAVI().minimum_private_variance_fraction

    # PyTorch's thread count is process-wide. Restore it to the caller's setting.
    previous_threads = torch.get_num_threads()
    torch.set_num_threads(_NUM_THREADS)
    try:
        source_observations = simulate_observations(
            n_source_samples,
            source_layout,
            generating_latent_dim=design.generating_latent_dim,
            signal_to_noise_ratio=design.signal_to_noise_ratio,
            seed=design.simulation_seed,
        )
        observations_by_case = _scaling_observations(
            cases, source_observations, source_layout
        )
        measurements = [
            _measure_case(
                case,
                observations,
                initialization_seed=design.initialization_seed,
                private_variance_fraction=private_variance_fraction,
                n_iterations=n_iterations,
                n_blocks=n_blocks,
            )
            for case, observations in zip(cases, observations_by_case, strict=True)
        ]
        parallel_info = torch.__config__.parallel_info()
    finally:
        torch.set_num_threads(previous_threads)

    return {
        "created_at": created_at,
        "source": collect_source_provenance(),
        "environment": collect_environment_provenance(device="cpu"),
        "simulation": {
            "n_samples": n_source_samples,
            "group_dims": source_layout.dims,
            "generating_latent_dim": design.generating_latent_dim,
            "signal_to_noise_ratio": design.signal_to_noise_ratio,
            "seed": design.simulation_seed,
        },
        "initialization_seed": design.initialization_seed,
        "execution": {
            "dtype": "float64",
            "mode": "eager",
            "num_threads": _NUM_THREADS,
            "torch_parallel_info": parallel_info,
            "iterations_per_block": n_iterations,
            "warmup_blocks": 1,
            "measured_blocks": n_blocks,
            "minimum_private_variance_fraction": private_variance_fraction,
        },
        "measurements": measurements,
    }


def _leading_group_columns(
    observations: torch.Tensor,
    source_layout: GroupLayout,
    group_dims: tuple[int, ...],
) -> torch.Tensor:
    """Select the leading columns of each generating group."""
    groups = source_layout.split(observations)
    # Materialize a contiguous (n_samples, sum(group_dims)) tensor so each
    # feature count is timed with the same memory layout.
    return torch.cat(
        [group[:, :dim] for group, dim in zip(groups, group_dims, strict=True)],
        dim=-1,
    )


def _scaling_observations(
    cases: tuple[ScalingCase, ...],
    source_observations: torch.Tensor,
    source_layout: GroupLayout,
) -> tuple[torch.Tensor, ...]:
    """Build nested size subsets and share baseline data for fitted-model sweeps."""
    baseline = cases[0].workload
    # The sample-count sweep varies the row prefix of a single feature subset.
    sample_sweep_observations = _leading_group_columns(
        source_observations, source_layout, baseline.group_dims
    )
    baseline_observations = sample_sweep_observations[: baseline.n_samples]
    observations_by_case = []
    for case in cases:
        workload = case.workload
        if case.sweep == "observation_dim":
            observations = _leading_group_columns(
                source_observations[: workload.n_samples],
                source_layout,
                workload.group_dims,
            )
        elif case.sweep == "n_samples":
            observations = sample_sweep_observations[: workload.n_samples]
        else:
            # Varying latent width or grouping changes how the model fits this tensor.
            observations = baseline_observations
        observations_by_case.append(observations)
    return tuple(observations_by_case)


def _bind_numerical_iteration(
    observations: torch.Tensor,
    prior: BayesianGaussianObservationPrior,
    private_variance_fraction: float,
) -> _NumericalIteration:
    """Bind the arguments that stay fixed across iterations of a dense fit."""
    # Match the solver's noise-variance floor for each observed feature.
    minimum_private_variance = (
        private_variance_fraction * observations.var(dim=0)
    ).clamp_min(torch.finfo(observations.dtype).eps)
    return partial(
        _cavi_step_and_elbo,
        observations,
        prior_ard_shape=prior.ard_shape,
        prior_ard_rate=prior.ard_rate,
        prior_offset_precision=prior.offset_precision,
        prior_noise_precision_shape=prior.noise_precision_shape,
        prior_noise_precision_rate=prior.noise_precision_rate,
        group_dims=prior.group_layout.dims,
        # All loadings are active, so use the solver's dense path.
        loading_mask=None,
        minimum_private_variance=minimum_private_variance,
    )


def _run_iteration_block(
    iteration: _NumericalIteration,
    parameters: GFAVariationalParameters,
    n_iterations: int,
) -> tuple[GFAVariationalParameters, torch.Tensor]:
    """Run consecutive iterations and return the final parameters and objective."""
    for _ in range(n_iterations):
        parameters, elbo = iteration(parameters)
    return parameters, elbo


def _measure_case(
    case: ScalingCase,
    observations: torch.Tensor,
    *,
    initialization_seed: int,
    private_variance_fraction: float,
    n_iterations: int,
    n_blocks: int,
) -> dict[str, object]:
    """Time numerical iteration blocks from one reproducible initialization."""
    workload = case.workload
    # Use the same fitting prior as the public model workflow.
    prior = GFAModel(
        group_layout=workload.group_dims,
        latent_dim=workload.fitted_latent_dim,
        dtype=observations.dtype,
        device=observations.device,
    ).prior
    generator = torch.Generator(device=observations.device).manual_seed(
        initialization_seed
    )
    variational_state = initialize_gfa_variational_state(
        observations, prior, generator=generator
    )
    initial_parameters = extract_variational_parameters(variational_state)
    iteration = _bind_numerical_iteration(
        observations, prior, private_variance_fraction
    )

    # Warm up the numerical libraries with the same work as a measured block.
    _run_iteration_block(iteration, initial_parameters, n_iterations)

    block_seconds = []
    for _ in range(n_blocks):
        start = perf_counter()
        final_parameters, final_elbo = _run_iteration_block(
            iteration, initial_parameters, n_iterations
        )
        elapsed_seconds = perf_counter() - start

        # Release the completed block before timing another. Check the
        # objective outside the measurement.
        del final_parameters
        if not math.isfinite(final_elbo.item()):
            msg = f"Non-finite final objective for {case}."
            raise FloatingPointError(msg)
        block_seconds.append(elapsed_seconds)

    lower_quartile, _, upper_quartile = quantiles(block_seconds, method="inclusive")
    return {
        **asdict(case),
        "block_seconds": block_seconds,
        "median_seconds_per_iteration": median(block_seconds) / n_iterations,
        "iqr_seconds_per_iteration": (upper_quartile - lower_quartile) / n_iterations,
    }
