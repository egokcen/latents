"""Compare scientific results and runtime across GFA fitting precisions."""

import logging
import math
import warnings
from dataclasses import asdict, replace
from datetime import UTC, datetime
from itertools import product
from time import perf_counter
from typing import Literal

import torch

from benchmarks._common.provenance import (
    collect_environment_provenance,
    collect_source_provenance,
)
from benchmarks._common.random import RandomStreamRole, torch_generator
from benchmarks.gfa.performance._runtime import (
    CUDA_MATMUL_PRECISION,
    torch_timing_settings,
)
from benchmarks.gfa.performance.design import FitTimingCase, fit_timing_cases
from benchmarks.gfa.simulation.dataset import sample_dataset
from benchmarks.gfa.simulation.generating_model import sample_generating_model
from latents.data import GroupLayout
from latents.gfa import GFAModel
from latents.gfa.analysis import analyze_dimensionality
from latents.gfa.fitting._variational_parameters import (
    GFAVariationalParameters,
    extract_variational_parameters,
    reconstruct_variational_state,
)
from latents.gfa.fitting.initialization import initialize_gfa_variational_state
from latents.gfa.fitting.solvers import CAVI
from latents.gfa.prediction import predict_leave_group_out, prediction_metrics

_SIMULATION_SEEDS = (31, 32, 33)
_GENERATING_LATENT_DIM = 5
_SIGNAL_TO_NOISE_RATIO = 1.0
_HELD_OUT_N_SAMPLES = 1_000
_PREPARATION_THREADS = 1
_FITTING_THREADS = 8

logger = logging.getLogger(__name__)


@torch.no_grad()
def run_precision_study(
    *,
    devices: tuple[Literal["cpu", "cuda"], ...] = ("cpu", "cuda"),
    smoke: bool = False,
) -> dict[str, object]:
    """Compare complete eager fits in single and double precision.

    Parameters
    ----------
    devices : tuple of {"cpu", "cuda"}, default ("cpu", "cuda")
        Distinct devices on which to fit each workload in both precisions.
    smoke : bool, default False
        Use one seed, small simulations, and a three-iteration fit limit.

    Returns
    -------
    dict of str to object
        JSON-compatible provenance and per-fit timings, convergence diagnostics,
        final evidence lower bound, and held-out prediction and dimensionality
        results. Numerical failures are recorded with the stage that failed.

    Raises
    ------
    ValueError
        If devices are missing, repeated, or unsupported.
    RuntimeError
        If CUDA is requested and no device is available.

    Notes
    -----
    For each seed, the smaller training dataset is a prefix of the larger one.
    Both share independent held-out samples drawn from the same generating model.
    Each workload has one central processing unit (CPU) double-precision
    initialization. Observations and initial parameters are cast or transferred
    before timing. Prediction and dimensionality are evaluated in double precision
    on the CPU after fitting.
    """
    unique_devices = set(devices)
    if (
        not devices
        or len(unique_devices) != len(devices)
        or unique_devices - {"cpu", "cuda"}
    ):
        msg = "Choose one or both of the cpu and cuda devices."
        raise ValueError(msg)
    uses_cuda = "cuda" in devices
    cases = tuple(
        case
        for case in fit_timing_cases(smoke=smoke)
        if case.name in ("scaling_baseline", "more_samples")
    )
    largest_workload = max(
        (case.workload for case in cases), key=lambda workload: workload.n_samples
    )
    group_layout = GroupLayout(largest_workload.group_dims)
    seeds = _SIMULATION_SEEDS[:1] if smoke else _SIMULATION_SEEDS
    held_out_n_samples = 32 if smoke else _HELD_OUT_N_SAMPLES
    solver = CAVI(max_iterations=3) if smoke else CAVI()
    warmup_solver = replace(solver, max_iterations=2)
    created_at = datetime.now(UTC).isoformat()

    measurements = []
    with torch_timing_settings(uses_cuda=uses_cuda):
        for seed in seeds:
            torch.set_num_threads(_PREPARATION_THREADS)
            training, held_out = _simulate_observations(
                group_layout, largest_workload.n_samples, held_out_n_samples, seed
            )
            for case in cases:
                torch.set_num_threads(_PREPARATION_THREADS)
                workload = case.workload
                observations = training[: workload.n_samples]
                reference_model = GFAModel(
                    group_layout=group_layout,
                    latent_dim=workload.fitted_latent_dim,
                    device=observations.device,
                    dtype=observations.dtype,
                )
                generator = torch_generator(
                    seed,
                    role=RandomStreamRole.FIT_INITIALIZATION,
                    identifiers=(workload.n_samples,),
                )
                initial = initialize_gfa_variational_state(
                    observations, reference_model.prior, generator=generator
                )
                parameters = extract_variational_parameters(initial)

                torch.set_num_threads(_FITTING_THREADS)
                for device, dtype in product(devices, (torch.float64, torch.float32)):
                    with warnings.catch_warnings(record=True) as fit_warnings:
                        warnings.simplefilter("always")
                        report = _fit_and_evaluate(
                            case,
                            observations,
                            held_out,
                            parameters,
                            seed=seed,
                            device=device,
                            dtype=dtype,
                            solver=solver,
                            warmup_solver=warmup_solver,
                        )
                    report["warnings"] = [
                        {
                            "category": warning.category.__name__,
                            "message": str(warning.message),
                        }
                        for warning in fit_warnings
                    ]
                    measurements.append(report)
        parallel_info = torch.__config__.parallel_info()

    return {
        "created_at": created_at,
        "source": collect_source_provenance(),
        "environment": collect_environment_provenance(
            device="cuda" if uses_cuda else "cpu"
        ),
        "simulation": {
            "seeds": seeds,
            "generating_latent_dim": _GENERATING_LATENT_DIM,
            "unitwise_signal_to_noise_ratio": _SIGNAL_TO_NOISE_RATIO,
            "held_out_n_samples": held_out_n_samples,
        },
        "execution": {
            "solver": asdict(solver),
            "fitting_threads": _FITTING_THREADS,
            "preparation_threads": _PREPARATION_THREADS,
            "torch_parallel_info": parallel_info,
            "warmup_max_iterations": warmup_solver.max_iterations,
            "cuda_matmul_precision": CUDA_MATMUL_PRECISION if uses_cuda else None,
            "evaluation_device": "cpu",
            "evaluation_dtype": "float64",
        },
        "measurements": measurements,
    }


def _simulate_observations(
    group_layout: GroupLayout,
    n_training_samples: int,
    n_held_out_samples: int,
    seed: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Draw training and held-out samples from one generating model."""
    model = sample_generating_model(
        group_layout,
        _GENERATING_LATENT_DIM,
        signal_to_noise_ratio=_SIGNAL_TO_NOISE_RATIO,
        generator=torch_generator(seed, role=RandomStreamRole.GENERATING_PARAMETERS),
    )
    training = sample_dataset(
        model,
        n_training_samples,
        latent_generator=torch_generator(seed, role=RandomStreamRole.TRAINING_LATENTS),
        noise_generator=torch_generator(seed, role=RandomStreamRole.TRAINING_NOISE),
    )
    held_out = sample_dataset(
        model,
        n_held_out_samples,
        latent_generator=torch_generator(seed, role=RandomStreamRole.HELD_OUT_LATENTS),
        noise_generator=torch_generator(seed, role=RandomStreamRole.HELD_OUT_NOISE),
    )
    return training.observations, held_out.observations


def _fit_and_evaluate(
    case: FitTimingCase,
    observations: torch.Tensor,
    held_out: torch.Tensor,
    parameters: GFAVariationalParameters,
    *,
    seed: int,
    device: Literal["cpu", "cuda"],
    dtype: torch.dtype,
    solver: CAVI,
    warmup_solver: CAVI,
) -> dict[str, object]:
    """Time one fit and evaluate its posterior using the common held-out data."""
    workload = case.workload
    model = GFAModel(
        group_layout=workload.group_dims,
        latent_dim=workload.fitted_latent_dim,
        dtype=dtype,
        device=device,
    )
    observations = observations.to(device=model.device, dtype=dtype)
    initial = reconstruct_variational_state(
        GFAVariationalParameters(
            *(tensor.to(device=model.device, dtype=dtype) for tensor in parameters)
        ),
        group_layout=model.group_layout,
        loading_mask=model.prior.loading_mask,
    )
    logger.info("Fitting %s, seed %d, on %s in %s", case.name, seed, device, dtype)
    record: dict[str, object] = {
        "name": case.name,
        "workload": asdict(workload),
        "simulation_seed": seed,
        "device": str(model.device),
        "dtype": str(dtype).removeprefix("torch."),
        "fit": None,
        "evaluation": None,
        "numerical_failure": None,
    }
    phase = "warmup"
    try:
        model.fit(observations, solver=warmup_solver, initial=initial)
        if device == "cuda":
            torch.cuda.synchronize(model.device)
        phase = "fit"
        # Providing the same initialization restarts the fit after warm-up.
        start = perf_counter()
        result = model.fit(observations, solver=solver, initial=initial)
        if device == "cuda":
            torch.cuda.synchronize(model.device)
        elapsed_seconds = perf_counter() - start
        record["fit"] = {
            "elapsed_seconds": elapsed_seconds,
            **asdict(result.status),
            "final_elbo": result.history.elbo[-1].item(),
        }
        phase = "evaluation"
        record["evaluation"] = _evaluate_model(model, held_out)
    except (FloatingPointError, torch.linalg.LinAlgError) as error:
        record["numerical_failure"] = {
            "phase": phase,
            "type": type(error).__name__,
            "message": str(error),
        }
        logger.warning("Numerical failure during %s: %s", phase, error)
    return record


def _evaluate_model(model: GFAModel, held_out: torch.Tensor) -> dict[str, object]:
    """Score fitted parameters in double precision on the CPU."""
    model.to(device="cpu", dtype=torch.float64)
    posterior = model.observation_posterior
    group_layout = model.group_layout
    predictions = predict_leave_group_out(
        held_out, posterior, prediction_group_layout=group_layout
    )
    pooled_r2 = prediction_metrics(held_out, predictions).r2.item()
    group_r2 = [
        prediction_metrics(observations, predicted).r2.item()
        for observations, predicted in zip(
            group_layout.split(held_out), group_layout.split(predictions), strict=True
        )
    ]
    if not all(math.isfinite(score) for score in (pooled_r2, *group_r2)):
        msg = f"Non-finite held-out R²: pooled={pooled_r2}, by group={group_r2}."
        raise FloatingPointError(msg)

    analysis = analyze_dimensionality(posterior)
    if not (
        torch.isfinite(analysis.shared_variance_fraction).all()
        and torch.isfinite(analysis.signal_to_noise_ratio).all()
    ):
        msg = "Non-finite shared-variance fractions or signal-to-noise ratios."
        raise FloatingPointError(msg)
    sharing_counts = [
        {"group_membership": pattern, "count": count}
        for pattern, count in zip(
            analysis.dimension_types.tolist(), analysis.counts.tolist(), strict=True
        )
        if any(pattern)
    ]
    selected_latent_count = analysis.significant_latent_mask.any(dim=0).sum().item()
    return {
        "held_out_r2": pooled_r2,
        "held_out_r2_by_group": group_r2,
        "selected_latent_count": selected_latent_count,
        "group_sharing_counts": sharing_counts,
        "shared_variance_fraction": analysis.shared_variance_fraction.tolist(),
        "signal_to_noise_ratio": analysis.signal_to_noise_ratio.tolist(),
        "shared_variance_threshold": analysis.shared_variance_threshold,
        "signal_to_noise_ratio_threshold": analysis.signal_to_noise_ratio_threshold,
        "dimensionality_method": analysis.method,
    }
