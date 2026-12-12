"""Tests for group factor analysis benchmark dimensionality metrics."""

from dataclasses import replace

import pytest
import torch
from torch.testing import assert_close

from benchmarks._common.metrics import (
    energy_outside_subspace_fraction,
    symmetric_subspace_error,
)
from benchmarks._common.design import Sweep
from benchmarks.gfa.dimensionality.design import DimensionalityDesign
from benchmarks.gfa.recovery.design import RecoveryDesign
from benchmarks.gfa.dimensionality.metrics import dimensionality_metrics
from benchmarks.gfa.fitting import GFAConditionFit, fit_condition
from benchmarks.gfa.dimensionality.simulation import simulate_dimensionality_grid
from benchmarks.gfa.recovery.simulation import simulate_recovery_sweep
from latents.gfa.analysis import analyze_dimensionality
from latents.gfa.fitting.solvers import CAVI


def _solver() -> CAVI:
    """Construct a short deterministic solver for metric tests."""
    return CAVI(
        max_iterations=2,
        relative_tolerance=0.0,
        absolute_tolerance=0.0,
    )


def _dimensionality_fit(
    *,
    dtype: torch.dtype = torch.float64,
) -> tuple[DimensionalityDesign, GFAConditionFit]:
    """Fit one compact dimensionality-study condition."""
    design = DimensionalityDesign(
        n_samples=(8,),
        signal_to_noise_ratio=(1.0,),
        group_dims=(6,),
        generating_latent_dim=2,
        fitted_latent_dim=3,
        n_repetitions=1,
        base_seed=70,
    )
    simulation = simulate_dimensionality_grid(
        design,
        repetition=0,
        dtype=dtype,
    )[0]
    condition_fit = fit_condition(
        simulation,
        solver=_solver(),
        generator=torch.Generator().manual_seed(71),
    )
    return design, condition_fit


@pytest.fixture(scope="module")
def dimensionality_case() -> tuple[DimensionalityDesign, GFAConditionFit]:
    """Provide one immutable dimensionality fit shared by metric tests."""
    return _dimensionality_fit()


class TestDimensionalityMetrics:
    """Test composition of dimensionality and selected-subspace metrics."""

    def test_uses_configured_analysis_and_selected_loading_columns(
        self,
        dimensionality_case: tuple[DimensionalityDesign, GFAConditionFit],
    ) -> None:
        """Analysis settings select the fitted loadings used for subspace metrics."""
        design, condition_fit = dimensionality_case
        posterior = condition_fit.model.observation_posterior
        analysis = analyze_dimensionality(
            posterior,
            shared_variance_threshold=design.shared_variance_threshold,
            signal_to_noise_ratio_threshold=(design.signal_to_noise_ratio_threshold),
            method=design.analysis_method,
        )
        selected_loading = posterior.mean_parameters.loading[
            :,
            analysis.significant_latent_mask[0],
        ]
        generating_loading = (
            condition_fit.simulation.generating_model.parameters.params.loading
        )

        actual = dimensionality_metrics(condition_fit, design=design)

        assert_close(
            actual.estimated_dimensionality,
            analysis.significant_latent_mask[0].sum(),
        )
        assert_close(
            actual.estimated_signal_to_noise_ratio,
            analysis.signal_to_noise_ratio[0],
        )
        assert selected_loading.shape[1] > 0
        assert_close(
            actual.generating_energy_outside_fitted_fraction,
            energy_outside_subspace_fraction(generating_loading, selected_loading),
        )
        assert_close(
            actual.fitted_energy_outside_generating_fraction,
            energy_outside_subspace_fraction(selected_loading, generating_loading),
        )
        assert_close(
            actual.loading_subspace_symmetric_error,
            symmetric_subspace_error(generating_loading, selected_loading),
        )

    def test_zero_selected_dimensions_have_no_fitted_loading_energy(
        self,
        dimensionality_case: tuple[DimensionalityDesign, GFAConditionFit],
    ) -> None:
        """The zero subspace misses all generating energy and has none of its own."""
        design, condition_fit = dimensionality_case
        # No finite fitted SNR can reach the dtype's largest finite value, so
        # the group-level threshold deliberately suppresses every dimension.
        unreachable_snr_threshold = torch.finfo(condition_fit.model.dtype).max
        zero_selection_design = replace(
            design,
            signal_to_noise_ratio_threshold=unreachable_snr_threshold,
        )

        actual = dimensionality_metrics(
            condition_fit,
            design=zero_selection_design,
        )

        assert actual.estimated_dimensionality.item() == 0
        assert_close(
            actual.generating_energy_outside_fitted_fraction,
            torch.tensor(1.0, dtype=condition_fit.model.dtype),
        )
        assert_close(
            actual.loading_subspace_symmetric_error,
            torch.tensor(1.0, dtype=condition_fit.model.dtype),
        )
        assert torch.isnan(actual.fitted_energy_outside_generating_fraction)

    def test_preserves_float32_dtype_and_device(self) -> None:
        """Continuous metrics follow a float32 fit's tensor options."""
        design, condition_fit = _dimensionality_fit(dtype=torch.float32)

        actual = dimensionality_metrics(condition_fit, design=design)

        continuous_values = (
            actual.estimated_signal_to_noise_ratio,
            actual.generating_energy_outside_fitted_fraction,
            actual.fitted_energy_outside_generating_fraction,
            actual.loading_subspace_symmetric_error,
        )
        assert all(value.dtype == torch.float32 for value in continuous_values)
        assert all(
            value.device == condition_fit.model.device for value in continuous_values
        )
        assert actual.estimated_dimensionality.device == condition_fit.model.device

    def test_rejects_recovery_study_fit(self) -> None:
        """Dimensionality metrics reject a recovery-study fit."""
        design = RecoveryDesign(
            n_samples=Sweep(8, (8,)),
            observation_dim_per_group=Sweep(3, (3,)),
            generating_latent_dim=Sweep(2, (2,)),
            n_groups=Sweep(1, (1,)),
            signal_to_noise_ratio=Sweep(1.0, (1.0,)),
            group_count_total_observation_dim=3,
            n_repetitions=1,
            held_out_n_samples=4,
            base_seed=72,
        )
        simulation = simulate_recovery_sweep(
            design,
            sweep="n_samples",
            repetition=0,
        )[0]
        condition_fit = fit_condition(
            simulation,
            solver=_solver(),
            generator=torch.Generator().manual_seed(73),
        )

        with pytest.raises(ValueError, match="dimensionality study"):
            dimensionality_metrics(
                condition_fit,
                design=DimensionalityDesign(),
            )
