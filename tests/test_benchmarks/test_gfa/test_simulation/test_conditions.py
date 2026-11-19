"""Tests for pairing across GFA benchmark simulation conditions."""

import pytest
import torch

from benchmarks.gfa.design import (
    DimensionalityDesign,
    RecoveryDesign,
    RecoverySweepName,
    Sweep,
)
from benchmarks.gfa.simulation import (
    DimensionalityConditionSimulation,
    RecoveryConditionSimulation,
    simulate_dimensionality_grid,
    simulate_recovery_sweep,
)


def _recovery_design(**changes: object) -> RecoveryDesign:
    """Construct a small complete recovery design for orchestration tests."""
    fields = {
        "n_samples": Sweep(6, (3, 6)),
        "observation_dim_per_group": Sweep(3, (1, 3)),
        "generating_latent_dim": Sweep(2, (1, 2)),
        "n_groups": Sweep(2, (1, 2)),
        "signal_to_noise_ratio": Sweep(1.0, (0.5, 2.0)),
        "group_count_total_observation_dim": 6,
        "n_repetitions": 2,
        "held_out_n_samples": 4,
        "base_seed": 123,
    }
    fields.update(changes)
    return RecoveryDesign(**fields)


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


class TestRecoverySweepSimulation:
    """Tests for sharing policies across recovery conditions."""

    def test_sample_count_conditions_use_nested_training_data(self) -> None:
        """Sample-count conditions are leading subsets of one maximum draw."""
        small, large = simulate_recovery_sweep(
            _recovery_design(),
            sweep="n_samples",
            repetition=0,
        )

        assert isinstance(small, RecoveryConditionSimulation)
        assert small.generating_model is large.generating_model
        assert small.held_out is large.held_out
        torch.testing.assert_close(
            small.training.latent_variables,
            large.training.latent_variables[:3],
            rtol=0,
            atol=0,
        )
        torch.testing.assert_close(
            small.training.standardized_noise,
            large.training.standardized_noise[:3],
            rtol=0,
            atol=0,
        )
        torch.testing.assert_close(
            small.training.observations,
            large.training.observations[:3],
            rtol=0,
            atol=0,
        )

    def test_observation_conditions_retain_units_within_each_group(self) -> None:
        """Observation subsets keep each group's leading units and parameters."""
        small, large = simulate_recovery_sweep(
            _recovery_design(),
            sweep="observation_dim_per_group",
            repetition=0,
        )
        expected_indices = torch.tensor([0, 3])
        large_params = large.generating_model.parameters.params
        small_params = small.generating_model.parameters.params

        assert small.condition.group_dims == (1, 1)
        torch.testing.assert_close(
            small_params.loading,
            large_params.loading.index_select(0, expected_indices),
        )
        torch.testing.assert_close(
            small_params.offset,
            large_params.offset.index_select(0, expected_indices),
        )
        torch.testing.assert_close(
            small.training.standardized_noise,
            large.training.standardized_noise.index_select(1, expected_indices),
        )
        torch.testing.assert_close(
            small.held_out.observations,
            large.held_out.observations.index_select(1, expected_indices),
        )
        # Observation subsetting does not change latent-variable draws or the
        # groupwise automatic relevance determination parameters.
        assert small.training.latent_variables is large.training.latent_variables
        torch.testing.assert_close(
            small.generating_model.parameters.ard,
            large.generating_model.parameters.ard,
            rtol=0,
            atol=0,
        )

    def test_signal_to_noise_ratio_conditions_share_standardized_draws(self) -> None:
        """Only noise scaling and observations change across SNR conditions."""
        low, high = simulate_recovery_sweep(
            _recovery_design(),
            sweep="signal_to_noise_ratio",
            repetition=0,
        )
        low_parameters = low.generating_model.parameters
        high_parameters = high.generating_model.parameters

        torch.testing.assert_close(
            low_parameters.params.loading,
            high_parameters.params.loading,
            rtol=0,
            atol=0,
        )
        torch.testing.assert_close(
            low_parameters.params.offset,
            high_parameters.params.offset,
            rtol=0,
            atol=0,
        )
        torch.testing.assert_close(low_parameters.ard, high_parameters.ard)
        assert low.training.latent_variables is high.training.latent_variables
        assert low.training.standardized_noise is high.training.standardized_noise
        assert low.held_out.latent_variables is high.held_out.latent_variables
        assert low.held_out.standardized_noise is high.held_out.standardized_noise
        assert not torch.equal(
            low_parameters.params.noise_precision,
            high_parameters.params.noise_precision,
        )
        assert not torch.equal(low.training.observations, high.training.observations)

        for simulation in (low, high):
            params = simulation.generating_model.parameters.params
            signal_variance = params.loading.square().sum(dim=-1)
            actual = signal_variance * params.noise_precision
            torch.testing.assert_close(
                actual,
                torch.full_like(actual, simulation.condition.signal_to_noise_ratio),
            )

    @pytest.mark.parametrize(
        "sweep",
        ["generating_latent_dim", "n_groups"],
    )
    def test_structural_conditions_use_independent_realizations(
        self,
        sweep: RecoverySweepName,
    ) -> None:
        """A structural change receives independent parameters and random data."""
        first, second = simulate_recovery_sweep(
            _recovery_design(),
            sweep=sweep,
            repetition=0,
        )

        assert first.generating_model is not second.generating_model
        assert not torch.equal(
            first.training.standardized_noise,
            second.training.standardized_noise,
        )
        if sweep == "generating_latent_dim":
            assert first.training.latent_variables.shape[-1] == 1
            assert second.training.latent_variables.shape[-1] == 2
        else:
            assert first.condition.group_dims == (6,)
            assert second.condition.group_dims == (3, 3)
            assert not torch.equal(
                first.generating_model.parameters.params.loading,
                second.generating_model.parameters.params.loading,
            )

    def test_training_and_held_out_streams_are_independent(self) -> None:
        """Prediction data do not reuse the training latent or noise streams."""
        simulation = simulate_recovery_sweep(
            _recovery_design(),
            sweep="n_samples",
            repetition=0,
        )[-1]

        assert not torch.equal(
            simulation.training.latent_variables[:4],
            simulation.held_out.latent_variables,
        )
        assert not torch.equal(
            simulation.training.standardized_noise[:4],
            simulation.held_out.standardized_noise,
        )

    def test_repetition_is_reproducible(self) -> None:
        """The same design and repetition reproduce every simulated quantity."""
        first = simulate_recovery_sweep(
            _recovery_design(),
            sweep="signal_to_noise_ratio",
            repetition=0,
        )
        second = simulate_recovery_sweep(
            _recovery_design(),
            sweep="signal_to_noise_ratio",
            repetition=0,
        )

        for first_condition, second_condition in zip(first, second, strict=True):
            torch.testing.assert_close(
                first_condition.generating_model.parameters.params.loading,
                second_condition.generating_model.parameters.params.loading,
                rtol=0,
                atol=0,
            )
            torch.testing.assert_close(
                first_condition.training.observations,
                second_condition.training.observations,
                rtol=0,
                atol=0,
            )
            torch.testing.assert_close(
                first_condition.held_out.observations,
                second_condition.held_out.observations,
                rtol=0,
                atol=0,
            )

    def test_structural_streams_do_not_depend_on_value_order(self) -> None:
        """Reordering structural values does not change their random draws."""
        forward = simulate_recovery_sweep(
            _recovery_design(
                generating_latent_dim=Sweep(2, (1, 2)),
            ),
            sweep="generating_latent_dim",
            repetition=0,
        )
        reverse = simulate_recovery_sweep(
            _recovery_design(
                generating_latent_dim=Sweep(2, (2, 1)),
            ),
            sweep="generating_latent_dim",
            repetition=0,
        )
        forward_by_dim = {
            simulation.condition.generating_latent_dim: simulation
            for simulation in forward
        }
        reverse_by_dim = {
            simulation.condition.generating_latent_dim: simulation
            for simulation in reverse
        }

        for latent_dim in (1, 2):
            torch.testing.assert_close(
                forward_by_dim[latent_dim].training.observations,
                reverse_by_dim[latent_dim].training.observations,
                rtol=0,
                atol=0,
            )

    def test_new_repetition_changes_independent_random_quantities(self) -> None:
        """A new repetition redraws parameters, training data, and held-out data."""
        first = simulate_recovery_sweep(
            _recovery_design(),
            sweep="n_samples",
            repetition=0,
        )[-1]
        second = simulate_recovery_sweep(
            _recovery_design(),
            sweep="n_samples",
            repetition=1,
        )[-1]

        assert not torch.equal(
            first.generating_model.parameters.params.loading,
            second.generating_model.parameters.params.loading,
        )
        assert not torch.equal(
            first.training.latent_variables,
            second.training.latent_variables,
        )
        assert not torch.equal(
            first.training.standardized_noise,
            second.training.standardized_noise,
        )
        assert not torch.equal(
            first.held_out.latent_variables,
            second.held_out.latent_variables,
        )
        assert not torch.equal(
            first.held_out.standardized_noise,
            second.held_out.standardized_noise,
        )

    def test_propagates_dtype(self) -> None:
        """The sweep-level interface preserves an explicitly requested dtype."""
        simulations = simulate_recovery_sweep(
            _recovery_design(),
            sweep="n_samples",
            repetition=0,
            dtype=torch.float32,
        )

        assert simulations[0].training.observations.dtype == torch.float32

    @pytest.mark.parametrize("repetition", [-1, 2])
    def test_rejects_repetition_outside_design(
        self,
        repetition: int,
    ) -> None:
        """Repetition indices must refer to a configured independent draw."""
        with pytest.raises(ValueError, match="repetition"):
            simulate_recovery_sweep(
                _recovery_design(),
                sweep="n_samples",
                repetition=repetition,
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
