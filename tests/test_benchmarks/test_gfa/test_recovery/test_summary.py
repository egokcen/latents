"""Tests for condition-level GFA recovery summaries."""

from dataclasses import replace

import pandas as pd
import pytest

from benchmarks.gfa.recovery.results import GFARecoveryResultRow
from benchmarks.gfa.recovery.summary import summarize_recovery_results


def _result_row(
    *,
    repetition: int,
    sweep: str = "n_samples",
    n_samples: int = 100,
    n_groups: int = 2,
    signal_to_noise_ratio: float = 1.0,
    metric_value: float = 1.0,
) -> GFARecoveryResultRow:
    """Construct one compact result row with controlled metric values."""
    prediction_r2 = metric_value if n_groups > 1 else None
    prediction_r2_limit = metric_value + 0.1 if n_groups > 1 else None
    prediction_mean_squared_error = metric_value + 0.2 if n_groups > 1 else None
    return GFARecoveryResultRow(
        benchmark_run_id="recovery-summary-test",
        sweep=sweep,
        repetition=repetition,
        n_samples=n_samples,
        observation_dim_per_group=3,
        generating_latent_dim=2,
        n_groups=n_groups,
        signal_to_noise_ratio=signal_to_noise_ratio,
        generating_method="gfa",
        fitted_method="gfa",
        solver="cavi",
        converged=True,
        stop_reason="converged",
        completed_iterations=10 + repetition,
        elbo_decreased=False,
        private_variance_floor_applied=False,
        loading_subspace_omission_error=metric_value,
        loading_subspace_symmetric_error=metric_value + 0.1,
        offset_relative_error=metric_value + 0.2,
        noise_variance_relative_error=metric_value + 0.3,
        ard_variance_relative_error=metric_value + 0.4,
        denoised_signal_r2=metric_value + 0.5,
        denoised_signal_r2_limit=metric_value + 0.6,
        prediction_r2=prediction_r2,
        prediction_r2_limit=prediction_r2_limit,
        prediction_mean_squared_error=prediction_mean_squared_error,
    )


class TestSummarizeRecoveryResults:
    """Test aggregation across repeated recovery conditions."""

    def test_calculates_condition_statistics_in_canonical_order(self) -> None:
        """Means, standard errors, and ordering follow the study contract."""
        rows = (
            _result_row(
                repetition=1,
                sweep="signal_to_noise_ratio",
                signal_to_noise_ratio=0.1,
                metric_value=5.0,
            ),
            _result_row(repetition=1, n_samples=1_000, metric_value=4.0),
            _result_row(repetition=0, n_samples=100, metric_value=1.0),
            _result_row(
                repetition=0,
                sweep="signal_to_noise_ratio",
                signal_to_noise_ratio=0.1,
                metric_value=3.0,
            ),
            _result_row(repetition=0, n_samples=1_000, metric_value=2.0),
            _result_row(repetition=1, n_samples=100, metric_value=3.0),
        )

        actual = summarize_recovery_results(rows)

        assert tuple(actual["sweep"]) == (
            "n_samples",
            "n_samples",
            "signal_to_noise_ratio",
        )
        assert tuple(actual["n_samples"]) == (100, 1_000, 100)
        first = actual.iloc[0]
        assert first["n_repetitions"] == 2
        assert first["n_converged"] == 2
        assert first["loading_subspace_omission_error_mean"] == 2.0
        assert first["loading_subspace_omission_error_standard_error"] == 1.0
        assert first["completed_iterations_median"] == 10.5
        assert first["completed_iterations_min"] == 10
        assert first["completed_iterations_max"] == 11

    def test_counts_fit_diagnostics(self) -> None:
        """Condition summaries retain convergence and numerical-warning counts."""
        first = _result_row(repetition=0)
        second = replace(
            _result_row(repetition=1),
            converged=False,
            stop_reason="max_iterations",
            elbo_decreased=True,
            private_variance_floor_applied=True,
        )

        actual = summarize_recovery_results((first, second)).iloc[0]

        assert actual["n_converged"] == 1
        assert actual["n_elbo_decreased"] == 1
        assert actual["n_private_variance_floor_applied"] == 1

    def test_one_group_prediction_summaries_are_missing(self) -> None:
        """Inapplicable prediction values remain missing after aggregation."""
        rows = tuple(
            _result_row(repetition=repetition, n_groups=1) for repetition in range(2)
        )

        actual = summarize_recovery_results(rows).iloc[0]

        assert pd.isna(actual["prediction_r2_mean"])
        assert pd.isna(actual["prediction_r2_standard_error"])
        assert pd.isna(actual["prediction_r2_limit_mean"])
        assert pd.isna(actual["prediction_r2_limit_standard_error"])

    @pytest.mark.parametrize(
        ("rows", "message"),
        [
            ((), "nonempty"),
            (
                (
                    _result_row(repetition=0),
                    replace(
                        _result_row(repetition=1),
                        benchmark_run_id="another-run",
                    ),
                ),
                "one benchmark run",
            ),
            (
                (
                    _result_row(repetition=0),
                    _result_row(repetition=0),
                ),
                "duplicate",
            ),
            (
                (
                    _result_row(repetition=0, n_samples=100),
                    _result_row(repetition=1, n_samples=100),
                    _result_row(repetition=0, n_samples=1_000),
                ),
                "same contiguous repetition set",
            ),
        ],
    )
    def test_rejects_incompatible_rows(
        self,
        rows: tuple[GFARecoveryResultRow, ...],
        message: str,
    ) -> None:
        """Malformed study collections fail before producing a summary."""
        with pytest.raises(ValueError, match=message):
            summarize_recovery_results(rows)
