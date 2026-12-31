"""Tests for the complete-fit timing study."""

from unittest.mock import Mock

import pytest
import torch

from benchmarks.gfa.performance import fit_timing
from benchmarks.gfa.performance.design import fit_timing_cases


def test_sample_counts_use_the_same_simulated_observations(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The baseline uses the first observations from the larger fit's dataset."""
    cases = fit_timing_cases(smoke=True)
    # Capture the observations passed to each workload without timing a fit.
    measure_case = Mock(return_value={})
    monkeypatch.setattr(fit_timing, "_measure_case", measure_case)

    fit_timing.run_fit_timing_study(cases)

    _, baseline_call, larger_call = measure_case.call_args_list
    baseline_observations = baseline_call.args[1]
    larger_observations = larger_call.args[1]
    assert len(baseline_observations) == cases[1].workload.n_samples
    assert len(larger_observations) == cases[2].workload.n_samples
    torch.testing.assert_close(
        baseline_observations,
        larger_observations[: len(baseline_observations)],
        rtol=0,
        atol=0,
    )
