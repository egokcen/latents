"""Tests for the numerical iteration timing comparisons."""

import math
from dataclasses import replace

import torch

from benchmarks.gfa.performance.design import ExecutionCase, fit_timing_cases
from benchmarks.gfa.performance.execution_comparison import run_execution_comparison

_CPU_CASE = ExecutionCase(
    fit_timing_cases(smoke=True)[0].workload, "cpu", torch.float64, 1
)


def test_cpu_report_contains_both_precision_measurements() -> None:
    """A paired run stores one measurement and two timings for each precision."""
    cases = (_CPU_CASE, replace(_CPU_CASE, dtype=torch.float32))

    report = run_execution_comparison(cases, n_iterations=2, n_blocks=2)

    measurements = report["measurements"]
    assert [measurement["dtype"] for measurement in measurements] == [
        "float64",
        "float32",
    ]
    for measurement in measurements:
        assert measurement["device"] == "cpu"
        assert measurement["num_threads"] == 1
        assert measurement["peak_gpu_allocated_bytes"] is None
        assert len(measurement["block_seconds"]) == 2
        assert all(
            math.isfinite(seconds) and seconds > 0
            for seconds in measurement["block_seconds"]
        )


def test_restores_caller_thread_count() -> None:
    """Changing PyTorch's thread count for a case leaves the caller's setting intact."""
    previous_threads = torch.get_num_threads()
    # Choose a different count from the caller's setting to exercise restoration.
    case = replace(_CPU_CASE, num_threads=2 if previous_threads == 1 else 1)

    run_execution_comparison((case,), n_iterations=1, n_blocks=2)

    assert torch.get_num_threads() == previous_threads
