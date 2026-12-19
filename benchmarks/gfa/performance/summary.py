"""Prepare compact performance summaries and their run provenance."""

from collections.abc import Mapping
from dataclasses import asdict
from statistics import quantiles

import pandas as pd

from benchmarks._common.manifest import BenchmarkManifest
from benchmarks.gfa.performance.design import (
    crossover_workloads,
    fit_timing_cases,
    named_execution_workloads,
)
from benchmarks.gfa.performance.workloads import GFAWorkload

SCALING_FILES = ("scaling.json", "scaling-summary.csv")
FIT_TIMING_FILES = ("fit-timing.json", "fit-timing-summary.csv")
EXECUTION_COMPARISON_FILES = (
    "execution-comparison.json",
    "execution-comparison-summary.csv",
)
PRECISION_FILES = ("precision.json", "precision-summary.csv")


def build_scaling_artifacts(
    report: Mapping[str, object],
) -> tuple[pd.DataFrame, BenchmarkManifest]:
    """Summarize the numerical iteration scaling sweeps.

    Parameters
    ----------
    report : mapping of str to object
        Completed scaling report with block timings and run provenance.

    Returns
    -------
    summary : pandas.DataFrame
        One row per workload with the median and quartiles of time per
        iteration. The quartiles use the inclusive convention of the timer.
    manifest : BenchmarkManifest
        Run configuration and provenance from the report.
    """
    manifest = _build_runtime_manifest(
        report, study_name="gfa_scaling", result_files=SCALING_FILES
    )
    n_iterations = report["execution"]["iterations_per_block"]
    rows = []
    for measurement in report["measurements"]:
        lower, _, upper = quantiles(measurement["block_seconds"], method="inclusive")
        rows.append(
            {
                "benchmark_run_id": manifest.benchmark_run_id,
                "sweep": measurement["sweep"],
                **_workload_columns(measurement["workload"]),
                "median_seconds_per_iteration": measurement[
                    "median_seconds_per_iteration"
                ],
                "q1_seconds_per_iteration": lower / n_iterations,
                "q3_seconds_per_iteration": upper / n_iterations,
            }
        )
    return pd.DataFrame(rows), manifest


def build_fit_timing_artifacts(
    report: Mapping[str, object],
) -> tuple[pd.DataFrame, BenchmarkManifest]:
    """Summarize complete-fit timings and stopping outcomes.

    Parameters
    ----------
    report : mapping of str to object
        Completed fit-timing report with repeated fit outcomes and run provenance.

    Returns
    -------
    summary : pandas.DataFrame
        One row per workload with the median and range of elapsed times.
        Iteration counts appear as a single count or a range, and the stop
        reasons include each observed reason once.
    manifest : BenchmarkManifest
        Run configuration and provenance from the report.
    """
    manifest = _build_runtime_manifest(
        report, study_name="gfa_fit_timing", result_files=FIT_TIMING_FILES
    )
    rows = []
    for measurement in report["measurements"]:
        fits = measurement["fits"]
        iterations = sorted({fit["completed_iterations"] for fit in fits})
        stop_reasons = sorted({fit["stop_reason"] for fit in fits})
        iteration_count = (
            iterations[0]
            if len(iterations) == 1
            else f"{iterations[0]}\N{EN DASH}{iterations[-1]}"
        )
        rows.append(
            {
                "benchmark_run_id": manifest.benchmark_run_id,
                "workload": measurement["name"],
                **_workload_columns(measurement["workload"]),
                "n_repetitions": len(fits),
                "completed_iterations": iteration_count,
                "stop_reason": ", ".join(stop_reasons),
                "median_elapsed_seconds": measurement["median_elapsed_seconds"],
                "min_elapsed_seconds": measurement["min_elapsed_seconds"],
                "max_elapsed_seconds": measurement["max_elapsed_seconds"],
            }
        )
    return pd.DataFrame(rows), manifest


def build_execution_comparison_artifacts(
    report: Mapping[str, object],
) -> tuple[pd.DataFrame, BenchmarkManifest]:
    """Summarize numerical iteration timings and preserve the run provenance.

    Parameters
    ----------
    report : mapping of str to object
        Completed execution comparison report, including its measured cases and
        the provenance recorded during timing.

    Returns
    -------
    summary : pandas.DataFrame
        One row per measured setting, including median time, interquartile
        range, first compiled call time, and peak accelerator allocation.
    manifest : BenchmarkManifest
        Run configuration and provenance from the report.
    """
    named_workloads = named_execution_workloads()
    named = {workload: name for name, workload in named_workloads.items()}
    named[fit_timing_cases(smoke=True)[0].workload] = "smoke"
    grid = set(crossover_workloads())
    measured_workloads = set()
    measured_grid = set()
    rows = []
    for measurement in report["measurements"]:
        shape = measurement["workload"]
        workload = GFAWorkload(
            shape["n_samples"], tuple(shape["group_dims"]), shape["fitted_latent_dim"]
        )
        measured_workloads.add(workload)
        in_grid = workload in grid
        if (
            in_grid
            and measurement["dtype"] == "float64"
            and measurement["num_threads"] == 8
        ):
            measured_grid.add(workload)
        rows.append(
            {
                "workload": named.get(workload),
                "n_samples": workload.n_samples,
                "observation_dim": workload.observation_dim,
                "fitted_latent_dim": workload.fitted_latent_dim,
                "n_groups": workload.n_groups,
                "in_crossover_grid": in_grid,
                "device": measurement["device"].split(":")[0],
                "dtype": measurement["dtype"],
                "num_threads": measurement["num_threads"],
                "mode": measurement["mode"],
                "median_seconds_per_iteration": measurement[
                    "median_seconds_per_iteration"
                ],
                "iqr_seconds_per_iteration": measurement["iqr_seconds_per_iteration"],
                "first_compiled_call_seconds": measurement[
                    "first_compiled_call_seconds"
                ],
                "peak_gpu_allocated_bytes": measurement["peak_gpu_allocated_bytes"],
            }
        )
    summary = pd.DataFrame(rows)
    # Keep byte counts as integers while allowing empty entries for CPU measurements.
    summary["peak_gpu_allocated_bytes"] = summary["peak_gpu_allocated_bytes"].astype(
        "Int64"
    )
    simulation = report["simulation"]
    configuration = {
        **simulation,
        "initialization_seed": report["initialization_seed"],
        "named_workloads": {
            name: asdict(workload)
            for workload, name in named.items()
            if workload in measured_workloads
        },
    }
    if measured_grid:
        baseline = named_workloads["scaling_baseline"]
        configuration["crossover_grid"] = {
            "n_samples": sorted({case.n_samples for case in measured_grid}),
            "observation_dim": sorted({case.observation_dim for case in measured_grid}),
            "fitted_latent_dim": baseline.fitted_latent_dim,
            "n_groups": baseline.n_groups,
            "dtype": "float64",
        }
    manifest = _build_manifest(
        report,
        study_name="gfa_execution_comparison",
        configuration=configuration,
        base_seed=simulation["seed"],
        result_files=EXECUTION_COMPARISON_FILES,
    )
    return summary, manifest


def build_precision_artifacts(
    report: Mapping[str, object],
) -> tuple[pd.DataFrame, BenchmarkManifest]:
    """Summarize paired precision fits and preserve the run provenance.

    Parameters
    ----------
    report : mapping of str to object
        Completed precision report with both precisions for each measured
        workload, seed, and device.

    Returns
    -------
    summary : pandas.DataFrame
        One row per pair, with held-out scores, selected dimensionality, and
        fit measurements. If a numerical failure prevents a fit or evaluation,
        the unavailable entries are empty. The raw report contains the details.
    manifest : BenchmarkManifest
        Run configuration and provenance from the report.

    Raises
    ------
    ValueError
        If any pair is missing a precision or has a duplicate measurement.
    """
    workloads = {}
    paired = {}
    for measurement in report["measurements"]:
        name = measurement["name"]
        workloads[name] = measurement["workload"]
        device = measurement["device"].split(":")[0]
        key = (name, device, measurement["simulation_seed"])
        members = paired.setdefault(key, {})
        dtype = measurement["dtype"]
        if dtype in members:
            msg = f"Duplicate precision measurement for {key} and {dtype}."
            raise ValueError(msg)
        members[dtype] = measurement

    rows = []
    # List each workload and device together, with its repetitions in seed order.
    keys = sorted(paired, key=lambda key: (workloads[key[0]]["n_samples"], key))
    for name, device, seed in keys:
        key = (name, device, seed)
        members = paired[key]
        if members.keys() != {"float64", "float32"}:
            msg = f"Expected a float64 and a float32 measurement for {key}."
            raise ValueError(msg)
        rows.append(_precision_pair(members["float64"], members["float32"], device))
    simulation = report["simulation"]
    manifest = _build_manifest(
        report,
        study_name="gfa_precision",
        configuration={**simulation, "workloads": workloads},
        # Each seed in the configuration defines its own random streams.
        base_seed=simulation["seeds"][0],
        result_files=PRECISION_FILES,
    )
    return pd.DataFrame(rows), manifest


def _precision_pair(
    double: Mapping[str, object], single: Mapping[str, object], device: str
) -> dict[str, object]:
    """Keep fit outcomes independently and score differences when both are available."""
    double_eval = double["evaluation"] or {}
    single_eval = single["evaluation"] or {}
    double_fit = double["fit"] or {}
    single_fit = single["fit"] or {}
    sharing_match = max_group_r2_difference = None
    if double_eval and single_eval:
        sharing_match = (
            double_eval["group_sharing_counts"] == single_eval["group_sharing_counts"]
        )
        max_group_r2_difference = max(
            abs(a - b)
            for a, b in zip(
                double_eval["held_out_r2_by_group"],
                single_eval["held_out_r2_by_group"],
                strict=True,
            )
        )

    return {
        "workload": double["name"],
        "n_samples": double["workload"]["n_samples"],
        "device": device,
        "simulation_seed": double["simulation_seed"],
        "group_sharing_match": sharing_match,
        "selected_latents_float64": double_eval.get("selected_latent_count"),
        "selected_latents_float32": single_eval.get("selected_latent_count"),
        "held_out_r2_float64": double_eval.get("held_out_r2"),
        "held_out_r2_float32": single_eval.get("held_out_r2"),
        "max_abs_group_r2_difference": max_group_r2_difference,
        "completed_iterations_float64": double_fit.get("completed_iterations"),
        "completed_iterations_float32": single_fit.get("completed_iterations"),
        "elapsed_seconds_float64": double_fit.get("elapsed_seconds"),
        "elapsed_seconds_float32": single_fit.get("elapsed_seconds"),
    }


def _workload_columns(workload: Mapping[str, object]) -> dict[str, int]:
    """Flatten the dimensions used by the Runtime Gallery."""
    group_dims = workload["group_dims"]
    return {
        "n_samples": workload["n_samples"],
        "observation_dim": sum(group_dims),
        "n_groups": len(group_dims),
        "fitted_latent_dim": workload["fitted_latent_dim"],
    }


def _build_runtime_manifest(
    report: Mapping[str, object], *, study_name: str, result_files: tuple[str, ...]
) -> BenchmarkManifest:
    """Record the shared simulation and initialization fields for runtime studies."""
    configuration = dict(report["simulation"])
    base_seed = configuration.pop("seed")
    configuration["initialization_seed"] = report["initialization_seed"]
    return _build_manifest(
        report,
        study_name=study_name,
        configuration=configuration,
        base_seed=base_seed,
        result_files=result_files,
    )


def _build_manifest(
    report: Mapping[str, object],
    *,
    study_name: str,
    configuration: Mapping[str, object],
    base_seed: int,
    result_files: tuple[str, ...],
) -> BenchmarkManifest:
    """Carry the original report's source and environment into the manifest."""
    commit = report["source"]["git_commit"]
    return BenchmarkManifest(
        benchmark_run_id=f"{study_name.replace('_', '-')}-{commit[:7]}",
        created_at=report["created_at"],
        study_name=study_name,
        study_configuration=configuration,
        source=report["source"],
        environment=report["environment"],
        execution=report["execution"],
        base_seed=base_seed,
        result_files=result_files,
    )
