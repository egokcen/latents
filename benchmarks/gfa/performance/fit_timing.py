"""Measure complete group factor analysis fits on representative workloads."""

import logging
from dataclasses import asdict, replace
from datetime import UTC, datetime
from statistics import median
from time import perf_counter

import torch

from benchmarks._common.provenance import (
    collect_environment_provenance,
    collect_source_provenance,
)
from benchmarks._common.validation import validate_positive_integer
from benchmarks.gfa._execution import execution_manifest_settings
from benchmarks.gfa.performance.design import FitTimingCase
from benchmarks.gfa.performance.workloads import GFAWorkload, simulate_observations
from latents.data import GroupLayout
from latents.gfa import GFAModel
from latents.gfa.fitting.result import GFAFitStatus
from latents.gfa.fitting.solvers import CAVI

_GENERATING_LATENT_DIM = 5
_SIGNAL_TO_NOISE_RATIO = 1.0
_SIMULATION_SEED = 31
_INITIALIZATION_SEED = 7
_NUM_THREADS = 1
# Exercise the updates and convergence checks without repeating a full fit.
_WARMUP_MAX_ITERATIONS = 3

logger = logging.getLogger(__name__)


def run_fit_timing_study(
    cases: tuple[FitTimingCase, ...],
    *,
    n_repetitions: int = 3,
    solver: CAVI | None = None,
) -> dict[str, object]:
    """Time repeated calls to the public model fitting method.

    Parameters
    ----------
    cases : tuple of FitTimingCase
        Nonempty workloads to evaluate on one central processing unit thread.
    n_repetitions : int, default 3
        Positive number of measured fits per workload.
    solver : CAVI or None, default None
        Coordinate ascent variational inference solver. `None` uses its default
        settings, including eager execution and the default convergence tolerances.

    Returns
    -------
    dict of str to object
        JSON-compatible run provenance, raw fit timings and outcomes, and
        per-workload elapsed-time summaries.

    Raises
    ------
    TypeError
        If `n_repetitions` is not an integer.
    ValueError
        If `cases` is empty or `n_repetitions` is nonpositive.

    Notes
    -----
    Each case runs one short warm-up fit. The timer surrounds `GFAModel.fit()`,
    including variational initialization, convergence checks, and construction
    of the fit result. Simulation and model construction precede timing.
    Repetitions use fresh models with identical observations and seeds so their
    variation reflects elapsed time for the same fitting problem.
    """
    validate_positive_integer("n_repetitions", n_repetitions)
    if not cases:
        msg = "At least one complete-fit timing case is required."
        raise ValueError(msg)

    created_at = datetime.now(UTC).isoformat()
    solver = CAVI() if solver is None else solver
    warmup_solver = replace(
        solver, max_iterations=min(solver.max_iterations, _WARMUP_MAX_ITERATIONS)
    )
    device = torch.device("cpu")
    execution = execution_manifest_settings(
        solver,
        n_workers=1,
        threads_per_worker=_NUM_THREADS,
        dtype=torch.float64,
        device=device,
    )

    # PyTorch's thread count is process-wide. Restore it before returning.
    previous_threads = torch.get_num_threads()
    try:
        torch.set_num_threads(_NUM_THREADS)
        datasets_by_group_dims = _simulate_datasets(cases)
        measurements = []
        for case in cases:
            workload = case.workload
            # Take the first samples so that fits with the same group layout
            # share generating parameters and overlapping observations.
            dataset = datasets_by_group_dims[workload.group_dims]
            observations = dataset[: workload.n_samples]
            measurements.append(
                _measure_case(case, observations, solver, warmup_solver, n_repetitions)
            )
        parallel_info = torch.__config__.parallel_info()
    finally:
        torch.set_num_threads(previous_threads)

    return {
        "created_at": created_at,
        "source": collect_source_provenance(),
        "environment": collect_environment_provenance(device=device),
        "simulation": {
            "generating_latent_dim": _GENERATING_LATENT_DIM,
            "signal_to_noise_ratio": _SIGNAL_TO_NOISE_RATIO,
            "seed": _SIMULATION_SEED,
            "datasets": [
                {"n_samples": dataset.shape[0], "group_dims": group_dims}
                for group_dims, dataset in datasets_by_group_dims.items()
            ],
        },
        "initialization_seed": _INITIALIZATION_SEED,
        "execution": {
            **execution,
            "torch_parallel_info": parallel_info,
            "measured_repetitions": n_repetitions,
            "warmup_fits": 1,
            "warmup_max_iterations": warmup_solver.max_iterations,
        },
        "measurements": measurements,
    }


def _simulate_datasets(
    cases: tuple[FitTimingCase, ...],
) -> dict[tuple[int, ...], torch.Tensor]:
    """Simulate a shared dataset for each distinct observation group layout."""
    # Generate enough samples to fit the largest workload with each layout.
    max_samples_by_group_dims = {}
    for case in cases:
        workload = case.workload
        group_dims = workload.group_dims
        max_samples_by_group_dims[group_dims] = max(
            max_samples_by_group_dims.get(group_dims, 0), workload.n_samples
        )
    return {
        group_dims: simulate_observations(
            n_samples,
            GroupLayout(group_dims),
            generating_latent_dim=_GENERATING_LATENT_DIM,
            signal_to_noise_ratio=_SIGNAL_TO_NOISE_RATIO,
            seed=_SIMULATION_SEED,
        )
        for group_dims, n_samples in max_samples_by_group_dims.items()
    }


def _measure_case(
    case: FitTimingCase,
    observations: torch.Tensor,
    solver: CAVI,
    warmup_solver: CAVI,
    n_repetitions: int,
) -> dict[str, object]:
    """Warm up and measure fresh fits starting from the same seed."""
    logger.info("Timing complete fits for %s", case.name)
    _time_fit(case.workload, observations, warmup_solver)
    fits = [
        _time_fit(case.workload, observations, solver) for _ in range(n_repetitions)
    ]
    times = [seconds for seconds, _ in fits]
    return {
        **asdict(case),
        "fits": [
            {"elapsed_seconds": seconds, **asdict(status)} for seconds, status in fits
        ],
        "median_elapsed_seconds": median(times),
        "min_elapsed_seconds": min(times),
        "max_elapsed_seconds": max(times),
    }


def _time_fit(
    workload: GFAWorkload, observations: torch.Tensor, solver: CAVI
) -> tuple[float, GFAFitStatus]:
    """Time the full fit call on a freshly constructed model."""
    model = GFAModel(
        group_layout=workload.group_dims,
        latent_dim=workload.fitted_latent_dim,
        dtype=observations.dtype,
        device=observations.device,
    )
    start = perf_counter()
    result = model.fit(observations, solver=solver, seed=_INITIALIZATION_SEED)
    elapsed_seconds = perf_counter() - start
    return elapsed_seconds, result.status
