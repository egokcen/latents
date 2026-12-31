"""Tests for typed group factor analysis dimensionality result rows."""

from dataclasses import replace

import pytest
import torch
from torch.testing import assert_close

from benchmarks.gfa.dimensionality.design import DimensionalityDesign
from benchmarks.gfa.dimensionality.metrics import dimensionality_metrics
from benchmarks.gfa.dimensionality.results import (
    GFADimensionalityResultRow,
    build_dimensionality_result_row,
)
from benchmarks.gfa.fitting import GFAConditionFit, fit_condition
from benchmarks.gfa.dimensionality.simulation import simulate_dimensionality_grid
from latents.gfa.fitting.solvers import CAVI


def _condition_fit() -> tuple[DimensionalityDesign, GFAConditionFit]:
    """Fit one compact dimensionality condition for result-row tests."""
    design = DimensionalityDesign(
        n_samples=(8,),
        signal_to_noise_ratio=(1.0,),
        group_dims=(6,),
        generating_latent_dim=2,
        fitted_latent_dim=3,
        n_repetitions=1,
        base_seed=80,
    )
    simulation = simulate_dimensionality_grid(design, repetition=0)[0]
    solver = CAVI(
        max_iterations=2,
        relative_tolerance=0.0,
        absolute_tolerance=0.0,
    )
    condition_fit = fit_condition(
        simulation,
        solver=solver,
        generator=torch.Generator().manual_seed(81),
    )
    return design, condition_fit


@pytest.fixture(scope="module")
def dimensionality_case() -> tuple[DimensionalityDesign, GFAConditionFit]:
    """Provide one immutable dimensionality fit for result-row tests."""
    return _condition_fit()


@pytest.fixture(scope="module")
def result_row(
    dimensionality_case: tuple[DimensionalityDesign, GFAConditionFit],
) -> GFADimensionalityResultRow:
    """Provide one complete flat dimensionality result row."""
    design, condition_fit = dimensionality_case
    return build_dimensionality_result_row(
        condition_fit,
        design=design,
        benchmark_run_id="gfa-dimensionality-test",
        repetition=0,
    )


class TestBuildDimensionalityResultRow:
    """Test conversion from a fitted condition to a flat row."""

    def test_maps_condition_design_and_fit_status(
        self,
        dimensionality_case: tuple[DimensionalityDesign, GFAConditionFit],
        result_row: GFADimensionalityResultRow,
    ) -> None:
        """Condition, analysis, and solver values populate their row fields."""
        design, condition_fit = dimensionality_case
        condition = condition_fit.simulation.condition
        status = condition_fit.result.status

        assert result_row.benchmark_run_id == "gfa-dimensionality-test"
        assert result_row.repetition == 0
        assert result_row.n_samples == condition.n_samples
        assert result_row.observation_dim == condition.group_dims[0]
        assert result_row.signal_to_noise_ratio == condition.signal_to_noise_ratio
        assert result_row.generating_latent_dim == condition.generating_latent_dim
        assert result_row.fitted_latent_dim == condition.fitted_latent_dim
        assert result_row.analysis_method == design.analysis_method
        assert result_row.shared_variance_threshold == design.shared_variance_threshold
        assert (
            result_row.signal_to_noise_ratio_threshold
            == design.signal_to_noise_ratio_threshold
        )
        assert result_row.converged == status.converged
        assert result_row.stop_reason == status.stop_reason
        assert result_row.completed_iterations == status.completed_iterations
        assert result_row.elbo_decreased == status.elbo_decreased
        assert (
            result_row.private_variance_floor_applied
            == status.private_variance_floor_applied
        )

    def test_converts_tensor_metrics_to_python_values(
        self,
        dimensionality_case: tuple[DimensionalityDesign, GFAConditionFit],
        result_row: GFADimensionalityResultRow,
    ) -> None:
        """Reporting preserves values while removing tensor storage."""
        design, condition_fit = dimensionality_case
        metrics = dimensionality_metrics(condition_fit, design=design)

        assert type(result_row.estimated_dimensionality) is int
        assert result_row.estimated_dimensionality == int(
            metrics.estimated_dimensionality.item()
        )
        expected = torch.stack(
            (
                metrics.estimated_signal_to_noise_ratio,
                metrics.generating_energy_outside_fitted_fraction,
                metrics.fitted_energy_outside_generating_fraction,
                metrics.loading_subspace_symmetric_error,
            )
        ).cpu()
        actual = torch.tensor(
            (
                result_row.estimated_signal_to_noise_ratio,
                result_row.generating_energy_outside_fitted_fraction,
                result_row.fitted_energy_outside_generating_fraction,
                result_row.loading_subspace_symmetric_error,
            ),
            dtype=expected.dtype,
        )
        assert_close(actual, expected)

    def test_leaves_undefined_fitted_energy_fraction_missing(
        self,
        dimensionality_case: tuple[DimensionalityDesign, GFAConditionFit],
    ) -> None:
        """A zero-dimensional fit stores no fitted energy fraction."""
        design, condition_fit = dimensionality_case
        # The largest finite value excludes all dimensions in this fitted model.
        threshold = torch.finfo(condition_fit.model.dtype).max
        row = build_dimensionality_result_row(
            condition_fit,
            design=replace(design, signal_to_noise_ratio_threshold=threshold),
            benchmark_run_id="gfa-dimensionality-test",
            repetition=0,
        )

        assert row.estimated_dimensionality == 0
        assert row.fitted_energy_outside_generating_fraction is None


class TestGFADimensionalityResultRow:
    """Test the flat dimensionality result-row contract."""

    @pytest.mark.parametrize(
        ("estimated_dimensionality", "dimensionality_error", "outcome"),
        [
            (1, -1, "underestimated"),
            (2, 0, "exact"),
            (3, 1, "overestimated"),
        ],
    )
    def test_accepts_consistent_dimensionality_outcomes(
        self,
        result_row: GFADimensionalityResultRow,
        estimated_dimensionality: int,
        dimensionality_error: int,
        outcome: str,
    ) -> None:
        """Signed errors distinguish underestimation, exactness, and excess."""
        actual = replace(
            result_row,
            estimated_dimensionality=estimated_dimensionality,
            dimensionality_error=dimensionality_error,
            dimensionality_outcome=outcome,
        )

        assert actual.dimensionality_outcome == outcome

    @pytest.mark.parametrize(
        ("changes", "message"),
        [
            ({"benchmark_run_id": ""}, "benchmark_run_id"),
            ({"estimated_dimensionality": 4}, "fitted_latent_dim"),
            ({"dimensionality_error": 100}, "dimensionality_error"),
            ({"estimated_signal_to_noise_ratio": float("nan")}, "finite"),
        ],
    )
    def test_rejects_inconsistent_or_nonfinite_values(
        self,
        result_row: GFADimensionalityResultRow,
        changes: dict[str, object],
        message: str,
    ) -> None:
        """Invalid identity, dimensionality, and numerical values fail clearly."""
        with pytest.raises(ValueError, match=message):
            replace(result_row, **changes)

    def test_rejects_outcome_inconsistent_with_error(
        self,
        result_row: GFADimensionalityResultRow,
    ) -> None:
        """The categorical outcome must match the signed error."""
        inconsistent_outcome = (
            "overestimated"
            if result_row.dimensionality_outcome != "overestimated"
            else "underestimated"
        )

        with pytest.raises(ValueError, match="dimensionality_outcome"):
            replace(result_row, dimensionality_outcome=inconsistent_outcome)

    def test_round_trips_through_csv_strings(
        self,
        result_row: GFADimensionalityResultRow,
    ) -> None:
        """CSV-style strings reconstruct the complete typed row."""
        encoded = {name: str(value) for name, value in result_row.to_dict().items()}

        actual = GFADimensionalityResultRow.from_dict(encoded)

        assert actual == result_row

    def test_rejects_unsupported_result_column(
        self,
        result_row: GFADimensionalityResultRow,
    ) -> None:
        """Schema validation rejects columns outside the result contract."""
        encoded = {name: str(value) for name, value in result_row.to_dict().items()}
        encoded["unexpected"] = "value"

        with pytest.raises(ValueError, match="unsupported"):
            GFADimensionalityResultRow.from_dict(encoded)
