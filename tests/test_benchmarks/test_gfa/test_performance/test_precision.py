"""Tests for paired numerical precision studies."""

from unittest.mock import Mock

import pytest
import torch

from benchmarks.gfa.performance import precision
from benchmarks.gfa.performance.summary import build_precision_artifacts


def test_pairs_share_training_inputs_and_held_out_data(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Each precision pair uses the same initialization and nested training data."""
    measure = Mock(side_effect=[{}, {}, {}, {}])
    monkeypatch.setattr(precision, "_fit_and_evaluate", measure)

    precision.run_precision_study(devices=("cpu",), smoke=True)

    small_double, small_single, large_double, large_single = measure.call_args_list
    for double, single in ((small_double, small_single), (large_double, large_single)):
        _, observations, held_out, parameters = double.args
        assert observations is single.args[1]
        assert held_out is single.args[2]
        assert parameters is single.args[3]
        assert double.kwargs["dtype"] == torch.float64
        assert single.kwargs["dtype"] == torch.float32

    # The larger fit adds training samples and evaluates the same held-out samples.
    small_observations, large_observations = small_double.args[1], large_double.args[1]
    large_prefix = large_observations[: len(small_observations)]
    torch.testing.assert_close(small_observations, large_prefix, rtol=0, atol=0)
    assert small_double.args[2] is large_double.args[2]


def test_numerical_evaluation_failure_preserves_fit_record(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A failed score leaves the completed fit in the report and keeps its pair."""
    evaluate = Mock(
        side_effect=[FloatingPointError("Non-finite held-out R²."), {}, {}, {}]
    )
    monkeypatch.setattr(precision, "_evaluate_model", evaluate)

    report = precision.run_precision_study(devices=("cpu",), smoke=True)

    failed, paired, *_ = report["measurements"]
    assert failed["fit"]["completed_iterations"] > 0
    assert failed["evaluation"] is None
    assert failed["numerical_failure"] == {
        "phase": "evaluation",
        "type": "FloatingPointError",
        "message": "Non-finite held-out R².",
    }
    assert paired["numerical_failure"] is None

    summary, _ = build_precision_artifacts(report)
    failed_pair = summary.iloc[0]
    completed_iterations = failed["fit"]["completed_iterations"]
    assert failed_pair["completed_iterations_float64"] == completed_iterations
    assert failed_pair["group_sharing_match"] is None
