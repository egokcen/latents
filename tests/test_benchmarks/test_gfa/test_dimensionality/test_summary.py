"""Tests for condition-level dimensionality-recovery summaries."""

from dataclasses import replace

import pandas as pd
import pytest

from benchmarks.gfa.dimensionality.results import GFADimensionalityResultRow
from benchmarks.gfa.dimensionality.summary import summarize_dimensionality_results


def _result_row(
    *,
    repetition: int,
    n_samples: int = 100,
    signal_to_noise_ratio: float = 1.0,
    dimensionality_error: int = 0,
    metric_value: float = 1.0,
) -> GFADimensionalityResultRow:
    """Construct one result row with controlled outcomes and metrics."""
    generating_latent_dim = 2
    estimated_dimensionality = generating_latent_dim + dimensionality_error
    if dimensionality_error < 0:
        dimensionality_outcome = "underestimated"
    elif dimensionality_error > 0:
        dimensionality_outcome = "overestimated"
    else:
        dimensionality_outcome = "exact"
    return GFADimensionalityResultRow(
        benchmark_run_id="dimensionality-summary-test",
        repetition=repetition,
        n_samples=n_samples,
        observation_dim=6,
        signal_to_noise_ratio=signal_to_noise_ratio,
        generating_latent_dim=generating_latent_dim,
        fitted_latent_dim=4,
        generating_method="gfa",
        fitted_method="gfa",
        solver="cavi",
        analysis_method="posterior_predictive",
        shared_variance_threshold=0.02,
        signal_to_noise_ratio_threshold=0.001,
        converged=True,
        stop_reason="converged",
        completed_iterations=10 + repetition,
        elbo_decreased=False,
        private_variance_floor_applied=False,
        estimated_dimensionality=estimated_dimensionality,
        dimensionality_error=dimensionality_error,
        dimensionality_outcome=dimensionality_outcome,
        estimated_signal_to_noise_ratio=metric_value,
        generating_energy_outside_fitted_fraction=(
            0.1 if estimated_dimensionality > 0 else 1.0
        ),
        fitted_energy_outside_generating_fraction=(
            0.05 if estimated_dimensionality > 0 else None
        ),
        loading_subspace_symmetric_error=metric_value + 0.2,
    )


class TestSummarizeDimensionalityResults:
    """Test aggregation across repeated dimensionality conditions."""

    def test_calculates_statistics_in_canonical_order(self) -> None:
        """Metrics, outcome counts, and ordering follow the study contract."""
        rows = (
            _result_row(
                repetition=1,
                n_samples=1_000,
                signal_to_noise_ratio=3.0,
                dimensionality_error=1,
                metric_value=6.0,
            ),
            _result_row(
                repetition=0,
                n_samples=100,
                signal_to_noise_ratio=3.0,
                dimensionality_error=-1,
                metric_value=3.0,
            ),
            _result_row(
                repetition=0,
                n_samples=1_000,
                signal_to_noise_ratio=3.0,
                dimensionality_error=-1,
                metric_value=4.0,
            ),
            _result_row(
                repetition=1,
                n_samples=100,
                signal_to_noise_ratio=3.0,
                dimensionality_error=1,
                metric_value=5.0,
            ),
            _result_row(
                repetition=1,
                n_samples=100,
                signal_to_noise_ratio=0.3,
                dimensionality_error=0,
                metric_value=2.0,
            ),
            _result_row(
                repetition=0,
                n_samples=100,
                signal_to_noise_ratio=0.3,
                dimensionality_error=0,
                metric_value=1.0,
            ),
        )

        actual = summarize_dimensionality_results(rows)

        assert tuple(
            zip(actual["n_samples"], actual["signal_to_noise_ratio"], strict=True)
        ) == (
            (100, 0.3),
            (100, 3.0),
            (1_000, 3.0),
        )
        second = actual.iloc[1]
        assert second["n_repetitions"] == 2
        assert second["n_underestimated"] == 1
        assert second["n_exact"] == 0
        assert second["n_overestimated"] == 1
        assert second["dimensionality_error_mean"] == 0.0
        assert second["dimensionality_error_standard_error"] == 1.0
        assert second["estimated_signal_to_noise_ratio_mean"] == 4.0
        assert second["estimated_signal_to_noise_ratio_standard_error"] == 1.0
        assert second["completed_iterations_median"] == 10.5
        assert second["completed_iterations_min"] == 10
        assert second["completed_iterations_max"] == 11

    def test_counts_fit_diagnostics(self) -> None:
        """Summaries retain convergence and numerical-warning counts."""
        first = _result_row(repetition=0)
        second = replace(
            _result_row(repetition=1),
            converged=False,
            stop_reason="max_iterations",
            elbo_decreased=True,
            private_variance_floor_applied=True,
        )

        actual = summarize_dimensionality_results((first, second)).iloc[0]

        assert actual["n_converged"] == 1
        assert actual["n_elbo_decreased"] == 1
        assert actual["n_private_variance_floor_applied"] == 1

    def test_single_repetition_standard_errors_are_missing(self) -> None:
        """One repetition cannot estimate between-repetition uncertainty."""
        actual = summarize_dimensionality_results((_result_row(repetition=0),)).iloc[0]

        assert pd.isna(actual["dimensionality_error_standard_error"])
        assert pd.isna(
            actual["generating_energy_outside_fitted_fraction_standard_error"]
        )

    def test_aggregates_only_defined_fitted_energy_fractions(self) -> None:
        """Two defined fractions give the mean and SEM across two contributing fits."""
        rows = (
            _result_row(repetition=0, dimensionality_error=-2),
            replace(
                _result_row(repetition=1),
                fitted_energy_outside_generating_fraction=0.25,
            ),
            replace(
                _result_row(repetition=2),
                fitted_energy_outside_generating_fraction=0.75,
            ),
        )

        actual = summarize_dimensionality_results(rows).iloc[0]

        assert actual["n_fits_with_fitted_loading_energy"] == 2
        assert actual["fitted_energy_outside_generating_fraction_mean"] == 0.5
        assert (
            actual["fitted_energy_outside_generating_fraction_standard_error"] == 0.25
        )

    def test_no_fitted_energy_fractions_leaves_missing_summary(self) -> None:
        """A condition without fitted loading energy has no mean or uncertainty."""
        row = _result_row(repetition=0, dimensionality_error=-2)

        actual = summarize_dimensionality_results((row,)).iloc[0]

        assert actual["n_fits_with_fitted_loading_energy"] == 0
        assert pd.isna(actual["fitted_energy_outside_generating_fraction_mean"])
        assert pd.isna(
            actual["fitted_energy_outside_generating_fraction_standard_error"]
        )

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
        rows: tuple[GFADimensionalityResultRow, ...],
        message: str,
    ) -> None:
        """Incomplete or inconsistent collections fail before aggregation."""
        with pytest.raises(ValueError, match=message):
            summarize_dimensionality_results(rows)
