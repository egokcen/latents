"""Tests for paired dimensionality-study simulations."""

from dataclasses import replace

import pytest
import torch

from benchmarks.gfa.dimensionality.design import DimensionalityDesign
from benchmarks.gfa.dimensionality.simulation import (
    DimensionalityConditionSimulation,
    simulate_dimensionality_grid,
)


def _dimensionality_design() -> DimensionalityDesign:
    """Construct a small dimensionality grid for orchestration tests."""
    return DimensionalityDesign(
        n_samples=(3, 6),
        signal_to_noise_ratio=(0.5, 2.0),
        group_dims=(5,),
        generating_latent_dim=2,
        fitted_latent_dim=4,
        n_repetitions=2,
        base_seed=456,
    )


class TestDimensionalityGridSimulation:
    """Tests for pairing across sample-count and SNR conditions."""

    def test_grid_pairs_sample_subsets_and_noise_scaling(self) -> None:
        """The factorial grid shares the intended maximum-size random draws."""
        simulations = simulate_dimensionality_grid(
            _dimensionality_design(),
            repetition=0,
        )
        small_low, small_high, large_low, large_high = simulations

        assert all(
            isinstance(simulation, DimensionalityConditionSimulation)
            for simulation in simulations
        )
        assert small_low.generating_model is large_low.generating_model
        assert small_high.generating_model is large_high.generating_model
        torch.testing.assert_close(
            small_low.training.latent_variables,
            large_low.training.latent_variables[:3],
            rtol=0,
            atol=0,
        )
        torch.testing.assert_close(
            small_low.training.standardized_noise,
            large_low.training.standardized_noise[:3],
            rtol=0,
            atol=0,
        )
        torch.testing.assert_close(
            small_low.training.latent_variables,
            small_high.training.latent_variables,
            rtol=0,
            atol=0,
        )
        torch.testing.assert_close(
            small_low.training.standardized_noise,
            small_high.training.standardized_noise,
            rtol=0,
            atol=0,
        )
        torch.testing.assert_close(
            small_low.generating_model.parameters.params.loading,
            small_high.generating_model.parameters.params.loading,
            rtol=0,
            atol=0,
        )
        assert not torch.equal(
            small_low.training.observations,
            small_high.training.observations,
        )

    def test_repetition_is_reproducible_and_independent(self) -> None:
        """A grid repetition is repeatable and a new repetition redraws it."""
        first = simulate_dimensionality_grid(
            _dimensionality_design(),
            repetition=0,
        )
        repeated = simulate_dimensionality_grid(
            _dimensionality_design(),
            repetition=0,
        )
        second = simulate_dimensionality_grid(
            _dimensionality_design(),
            repetition=1,
        )

        torch.testing.assert_close(
            first[-1].training.observations,
            repeated[-1].training.observations,
            rtol=0,
            atol=0,
        )
        assert not torch.equal(
            first[-1].generating_model.parameters.params.loading,
            second[-1].generating_model.parameters.params.loading,
        )
        assert not torch.equal(
            first[-1].training.latent_variables,
            second[-1].training.latent_variables,
        )
        assert not torch.equal(
            first[-1].training.standardized_noise,
            second[-1].training.standardized_noise,
        )

    def test_rejects_insignificant_generating_latent(self) -> None:
        """A generating latent below the cutoff invalidates the repetition."""
        # With two generating variables, at least one explains at most half
        # of the shared variance, regardless of the particular loading draw.
        design = replace(_dimensionality_design(), shared_variance_threshold=0.51)

        with pytest.raises(
            ValueError, match=r"repetition 1, .* below the configured fraction"
        ):
            simulate_dimensionality_grid(design, repetition=1)
