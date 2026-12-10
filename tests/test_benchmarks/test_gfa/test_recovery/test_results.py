"""Tests for typed GFA recovery result rows."""

from dataclasses import replace

import pytest
import torch

from benchmarks.gfa.design import RecoveryDesign, Sweep
from benchmarks.gfa.fitting import GFAConditionFit, fit_condition
from benchmarks.gfa.recovery.metrics import (
    held_out_prediction_metrics,
    recovery_limits,
    recovery_metrics,
)
from benchmarks.gfa.recovery.results import (
    GFARecoveryResultRow,
    build_recovery_result_row,
)
from benchmarks.gfa.recovery.simulation import simulate_recovery_sweep
from latents.gfa.fitting.solvers import CAVI


def _condition_fit(*, n_groups: int = 2) -> GFAConditionFit:
    """Fit one compact recovery condition for result-row tests."""
    design = RecoveryDesign(
        n_samples=Sweep(8, (8,)),
        observation_dim_per_group=Sweep(3, (3,)),
        generating_latent_dim=Sweep(2, (2,)),
        n_groups=Sweep(n_groups, (n_groups,)),
        signal_to_noise_ratio=Sweep(1.0, (1.0,)),
        group_count_total_observation_dim=3 * n_groups,
        n_repetitions=1,
        held_out_n_samples=4,
        base_seed=50,
    )
    simulation = simulate_recovery_sweep(
        design,
        sweep="n_samples",
        repetition=0,
    )[0]
    solver = CAVI(
        max_iterations=2,
        relative_tolerance=0.0,
        absolute_tolerance=0.0,
    )
    return fit_condition(
        simulation,
        solver=solver,
        generator=torch.Generator().manual_seed(51),
    )


@pytest.fixture(scope="module")
def condition_fit() -> GFAConditionFit:
    """Provide one immutable recovery fit shared by result-row tests."""
    return _condition_fit()


@pytest.fixture(scope="module")
def result_row(condition_fit: GFAConditionFit) -> GFARecoveryResultRow:
    """Provide one complete flat recovery result row."""
    return build_recovery_result_row(
        condition_fit,
        benchmark_run_id="gfa-recovery-test",
        repetition=0,
    )


class TestBuildRecoveryResultRow:
    """Test conversion from a fitted condition to a flat row."""

    def test_maps_condition_and_fit_status(
        self,
        condition_fit: GFAConditionFit,
        result_row: GFARecoveryResultRow,
    ) -> None:
        """Condition values and solver diagnostics populate their row fields."""
        condition = condition_fit.simulation.condition
        status = condition_fit.result.status

        assert result_row.benchmark_run_id == "gfa-recovery-test"
        assert result_row.sweep == condition.sweep
        assert result_row.repetition == 0
        assert result_row.n_samples == condition.n_samples
        assert result_row.observation_dim_per_group == 3
        assert result_row.generating_latent_dim == condition.generating_latent_dim
        assert result_row.n_groups == condition.n_groups
        assert result_row.signal_to_noise_ratio == condition.signal_to_noise_ratio
        assert result_row.generating_method == "gfa"
        assert result_row.fitted_method == "gfa"
        assert result_row.solver == "cavi"
        assert result_row.converged == status.converged
        assert result_row.stop_reason == status.stop_reason
        assert result_row.completed_iterations == status.completed_iterations
        assert result_row.elbo_decreased == status.elbo_decreased
        assert (
            result_row.private_variance_floor_applied
            == status.private_variance_floor_applied
        )

    def test_converts_tensor_metrics_to_python_floats(
        self,
        condition_fit: GFAConditionFit,
        result_row: GFARecoveryResultRow,
    ) -> None:
        """Reporting preserves metric values while removing tensor storage."""
        recovery = recovery_metrics(condition_fit)
        limits = recovery_limits(condition_fit.simulation)
        prediction = held_out_prediction_metrics(condition_fit)
        assert prediction is not None
        assert limits.prediction_r2 is not None

        expected = (
            recovery.loading_subspace_omission_error,
            recovery.loading_subspace_symmetric_error,
            recovery.offset_relative_error,
            recovery.noise_variance_relative_error,
            recovery.ard_variance_relative_error,
            recovery.denoised_signal_r2,
            limits.denoised_signal_r2,
            prediction.r2,
            limits.prediction_r2,
            prediction.mean_squared_error,
        )
        actual = (
            result_row.loading_subspace_omission_error,
            result_row.loading_subspace_symmetric_error,
            result_row.offset_relative_error,
            result_row.noise_variance_relative_error,
            result_row.ard_variance_relative_error,
            result_row.denoised_signal_r2,
            result_row.denoised_signal_r2_limit,
            result_row.prediction_r2,
            result_row.prediction_r2_limit,
            result_row.prediction_mean_squared_error,
        )
        assert all(type(value) is float for value in actual)
        torch.testing.assert_close(
            torch.tensor(actual, dtype=expected[0].dtype),
            torch.stack(expected).cpu(),
        )

    def test_one_group_stores_missing_prediction_values(self) -> None:
        """A one-group condition records every prediction value as missing."""
        condition_fit = _condition_fit(n_groups=1)

        actual = build_recovery_result_row(
            condition_fit,
            benchmark_run_id="gfa-recovery-one-group",
            repetition=0,
        )

        assert actual.prediction_r2 is None
        assert actual.prediction_r2_limit is None
        assert actual.prediction_mean_squared_error is None


class TestGFARecoveryResultRow:
    """Test the flat result-row contract."""

    def test_to_dict_preserves_column_order(
        self,
        result_row: GFARecoveryResultRow,
    ) -> None:
        """The serialized mapping follows the documented semantic grouping."""
        assert tuple(result_row.to_dict()) == (
            "benchmark_run_id",
            "sweep",
            "repetition",
            "n_samples",
            "observation_dim_per_group",
            "generating_latent_dim",
            "n_groups",
            "signal_to_noise_ratio",
            "generating_method",
            "fitted_method",
            "solver",
            "converged",
            "stop_reason",
            "completed_iterations",
            "elbo_decreased",
            "private_variance_floor_applied",
            "loading_subspace_omission_error",
            "loading_subspace_symmetric_error",
            "offset_relative_error",
            "noise_variance_relative_error",
            "ard_variance_relative_error",
            "denoised_signal_r2",
            "denoised_signal_r2_limit",
            "prediction_r2",
            "prediction_r2_limit",
            "prediction_mean_squared_error",
        )

    @pytest.mark.parametrize(
        ("changes", "message"),
        [
            ({"benchmark_run_id": ""}, "benchmark_run_id"),
            ({"repetition": -1}, "repetition"),
        ],
    )
    def test_rejects_invalid_identity_fields(
        self,
        result_row: GFARecoveryResultRow,
        changes: dict[str, object],
        message: str,
    ) -> None:
        """Invalid run identifiers and repetition indices are rejected."""
        with pytest.raises(ValueError, match=message):
            replace(result_row, **changes)

    def test_accepts_missing_prediction_values(
        self,
        result_row: GFARecoveryResultRow,
    ) -> None:
        """All prediction values may be absent for an inapplicable condition."""
        actual = replace(
            result_row,
            n_groups=1,
            prediction_r2=None,
            prediction_r2_limit=None,
            prediction_mean_squared_error=None,
        )

        assert actual.prediction_r2 is None
        assert actual.prediction_r2_limit is None
        assert actual.prediction_mean_squared_error is None

    def test_rejects_partially_missing_prediction_values(
        self,
        result_row: GFARecoveryResultRow,
    ) -> None:
        """Missing and numeric prediction values cannot be mixed."""
        with pytest.raises(ValueError, match="Prediction values"):
            replace(result_row, prediction_r2=None)
