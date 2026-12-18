"""Compare numerical group factor analysis iteration times across execution settings."""

import logging
import math
import os
from collections import defaultdict
from collections.abc import Iterator
from contextlib import contextmanager, nullcontext
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path
from statistics import median, quantiles
from tempfile import TemporaryDirectory
from time import perf_counter

import torch

from benchmarks._common.provenance import (
    collect_environment_provenance,
    collect_source_provenance,
)
from benchmarks._common.validation import validate_positive_integer
from benchmarks.gfa.performance.design import ExecutionCase
from benchmarks.gfa.performance.iteration import (
    bind_numerical_iteration,
    run_iteration_block,
)
from benchmarks.gfa.performance.workloads import GFAWorkload, simulate_observations
from latents.data import GroupLayout
from latents.gfa import GFAModel
from latents.gfa.fitting._variational_parameters import (
    GFAVariationalParameters,
    extract_variational_parameters,
)
from latents.gfa.fitting.initialization import initialize_gfa_variational_state
from latents.gfa.fitting.solvers import CAVI

_GENERATING_LATENT_DIM = 5
_SIGNAL_TO_NOISE_RATIO = 1.0
_SIMULATION_SEED = 31
_INITIALIZATION_SEED = 7
_PREPARATION_THREADS = 1
_CUDA_MATMUL_PRECISION = "ieee"

logger = logging.getLogger(__name__)


@torch.no_grad()
def run_execution_comparison(
    cases: tuple[ExecutionCase, ...],
    *,
    n_iterations: int = 100,
    n_blocks: int = 5,
) -> dict[str, object]:
    """Time eager and compiled numerical iterations on matched inputs.

    Parameters
    ----------
    cases : tuple of ExecutionCase
        Nonempty collection of workloads and settings to measure.
    n_iterations : int, default 100
        Positive number of consecutive iterations per timing block.
    n_blocks : int, default 5
        Number of measured blocks per case, at least two. Each case also runs
        one untimed warm-up block.

    Returns
    -------
    dict of str to object
        JSON-compatible run provenance, block timings, and per-case summaries.
        Compiled cases also report the elapsed time of their first call.
        CUDA cases also report peak PyTorch tensor allocation during measurement,
        including the resident inputs.

    Raises
    ------
    TypeError
        If either block setting is not an integer.
    ValueError
        If the case collection is empty or either block setting is too small.
    RuntimeError
        If a CUDA case is requested without an available device.
    FloatingPointError
        If the final evidence lower bound of a measured block is non-finite.

    Notes
    -----
    Simulate and initialize each workload once in double precision on the central
    processing unit (CPU). Cast or transfer those inputs before timing each case.
    Every block begins at the same initial parameters and times the consecutive
    updates, evidence lower bound calculations, and Python loop.
    Each compiled case resets PyTorch's in-memory compiler state and starts in
    fresh on-disk compiler caches.
    """
    validate_positive_integer("n_iterations", n_iterations)
    validate_positive_integer("n_blocks", n_blocks)
    if not cases:
        msg = "At least one execution comparison case is required."
        raise ValueError(msg)
    if n_blocks < 2:
        msg = "n_blocks must be at least two."
        raise ValueError(msg)
    uses_cuda = any(case.device == "cuda" for case in cases)
    if uses_cuda and not torch.cuda.is_available():
        msg = "The execution comparison requests CUDA but no device is available."
        raise RuntimeError(msg)
    uses_compilation = any(case.mode == "compiled" for case in cases)

    created_at = datetime.now(UTC).isoformat()
    cases_by_workload = defaultdict(list)
    for case in cases:
        cases_by_workload[case.workload].append(case)
    private_variance_fraction = CAVI().minimum_private_variance_fraction

    # Thread count and CUDA matrix multiplication precision are process-wide settings.
    previous_threads = torch.get_num_threads()
    previous_cuda_precision = (
        torch.backends.cuda.matmul.fp32_precision if uses_cuda else None
    )
    measurements = []
    parallel_info = {}
    try:
        if uses_cuda:
            torch.backends.cuda.matmul.fp32_precision = _CUDA_MATMUL_PRECISION
        for workload, workload_cases in cases_by_workload.items():
            # Keep input preparation consistent even when case thread counts differ.
            torch.set_num_threads(_PREPARATION_THREADS)
            observations, initial_parameters = _prepare_inputs(workload)
            for case in workload_cases:
                torch.set_num_threads(case.num_threads)
                thread_label = str(case.num_threads)
                if thread_label not in parallel_info:
                    parallel_info[thread_label] = torch.__config__.parallel_info()
                cache = (
                    _fresh_compiler_cache()
                    if case.mode == "compiled"
                    else nullcontext()
                )
                with cache:
                    measurement = _measure_case(
                        case,
                        observations,
                        initial_parameters,
                        private_variance_fraction=private_variance_fraction,
                        n_iterations=n_iterations,
                        n_blocks=n_blocks,
                    )
                measurements.append(measurement)
    finally:
        torch.set_num_threads(previous_threads)
        if previous_cuda_precision is not None:
            torch.backends.cuda.matmul.fp32_precision = previous_cuda_precision

    return {
        "created_at": created_at,
        "source": collect_source_provenance(),
        "environment": collect_environment_provenance(
            device="cuda" if uses_cuda else "cpu"
        ),
        "simulation": {
            "generating_latent_dim": _GENERATING_LATENT_DIM,
            "signal_to_noise_ratio": _SIGNAL_TO_NOISE_RATIO,
            "seed": _SIMULATION_SEED,
        },
        "initialization_seed": _INITIALIZATION_SEED,
        "execution": {
            "preparation_threads": _PREPARATION_THREADS,
            "torch_parallel_info_by_threads": parallel_info,
            "iterations_per_block": n_iterations,
            "warmup_blocks": 1,
            "measured_blocks": n_blocks,
            "minimum_private_variance_fraction": private_variance_fraction,
            "cuda_matmul_precision": _CUDA_MATMUL_PRECISION if uses_cuda else None,
            "cuda_timing_synchronization": "block_boundaries" if uses_cuda else None,
            "compilation": (
                {
                    "backend": "inductor",
                    "fullgraph": True,
                    "cache_policy": "fresh_disk_caches_and_compiler_reset_per_case",
                    "timed_block_stance": "fail_on_recompile",
                }
                if uses_compilation
                else None
            ),
        },
        "measurements": measurements,
    }


@contextmanager
def _fresh_compiler_cache() -> Iterator[None]:
    """Give one compiled case empty disk caches and a fresh compiler trace."""
    with TemporaryDirectory(prefix="latents-compile-") as cache_directory:
        path = Path(cache_directory)
        # Redirect both caches even if the caller has configured their own paths.
        caches = {
            "TORCHINDUCTOR_CACHE_DIR": str(path / "inductor"),
            "TRITON_CACHE_DIR": str(path / "triton"),
        }
        previous = {name: os.environ.get(name) for name in caches}
        os.environ.update(caches)
        try:
            torch.compiler.reset()
            yield
        finally:
            for name, value in previous.items():
                if value is None:
                    os.environ.pop(name, None)
                else:
                    os.environ[name] = value
            # The temporary files are about to disappear. Drop their compiled graphs.
            torch.compiler.reset()


def _prepare_inputs(
    workload: GFAWorkload,
) -> tuple[torch.Tensor, GFAVariationalParameters]:
    """Create one double-precision starting point for all settings of a workload."""
    group_layout = GroupLayout(workload.group_dims)
    observations = simulate_observations(
        workload.n_samples,
        group_layout,
        generating_latent_dim=_GENERATING_LATENT_DIM,
        signal_to_noise_ratio=_SIGNAL_TO_NOISE_RATIO,
        seed=_SIMULATION_SEED,
    )
    prior = GFAModel(
        group_layout=group_layout,
        latent_dim=workload.fitted_latent_dim,
        dtype=observations.dtype,
        device=observations.device,
    ).prior
    generator = torch.Generator().manual_seed(_INITIALIZATION_SEED)
    initial = initialize_gfa_variational_state(observations, prior, generator=generator)
    return observations, extract_variational_parameters(initial)


def _measure_case(
    case: ExecutionCase,
    observations: torch.Tensor,
    initial_parameters: GFAVariationalParameters,
    *,
    private_variance_fraction: float,
    n_iterations: int,
    n_blocks: int,
) -> dict[str, object]:
    """Warm up and measure numerical iterations with inputs on the target device."""
    logger.info(
        "Timing %s %s on %s in %s with %d PyTorch threads",
        case.mode,
        case.workload,
        case.device,
        case.dtype,
        case.num_threads,
    )
    observations = observations.to(device=case.device, dtype=case.dtype)
    initial_parameters = GFAVariationalParameters(
        *(
            tensor.to(device=case.device, dtype=case.dtype)
            for tensor in initial_parameters
        )
    )
    prior = GFAModel(
        group_layout=case.workload.group_dims,
        latent_dim=case.workload.fitted_latent_dim,
        dtype=case.dtype,
        device=case.device,
    ).prior
    iteration = bind_numerical_iteration(observations, prior, private_variance_fraction)
    device = observations.device
    compiled = case.mode == "compiled"
    first_compiled_call_seconds = None
    if compiled:
        # Initialize the numerical libraries before timing the first compiled call.
        iteration(initial_parameters)
        iteration = bind_numerical_iteration(
            observations, prior, private_variance_fraction, compiled=True
        )
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        start = perf_counter()
        first_result = iteration(initial_parameters)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        first_compiled_call_seconds = perf_counter() - start
        del first_result

    # Warm up on the initial parameters and the outputs of the previous iteration.
    run_iteration_block(iteration, initial_parameters, n_iterations)
    if device.type == "cuda":
        # Start the memory measurement after all warm-up work has finished.
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)

    block_seconds = []
    stance = (
        torch.compiler.set_stance("fail_on_recompile") if compiled else nullcontext()
    )
    with stance:
        for _ in range(n_blocks):
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            start = perf_counter()
            parameters, elbo = run_iteration_block(
                iteration, initial_parameters, n_iterations
            )
            if device.type == "cuda":
                # Wait for the timed work to finish before reading the host clock.
                torch.cuda.synchronize(device)
            block_seconds.append(perf_counter() - start)

            # Check the objective and release the block's outputs outside the timer.
            if not math.isfinite(elbo.item()):
                msg = f"Non-finite final objective for {case}."
                raise FloatingPointError(msg)
            del parameters, elbo

    peak_gpu_allocated_bytes = (
        torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None
    )
    lower_quartile, _, upper_quartile = quantiles(block_seconds, method="inclusive")
    return {
        "workload": asdict(case.workload),
        "device": str(device),
        "dtype": str(case.dtype).removeprefix("torch."),
        "num_threads": case.num_threads,
        "mode": case.mode,
        "first_compiled_call_seconds": first_compiled_call_seconds,
        "block_seconds": block_seconds,
        "median_seconds_per_iteration": median(block_seconds) / n_iterations,
        "iqr_seconds_per_iteration": (upper_quartile - lower_quartile) / n_iterations,
        "peak_gpu_allocated_bytes": peak_gpu_allocated_bytes,
    }
