"""Tests for group factor analysis benchmark designs."""

import json

import pytest

from benchmarks.gfa.design import (
    DimensionalityDesign,
    RecoveryDesign,
    Sweep,
    dimensionality_conditions,
    recovery_conditions,
)


class TestSweep:
    """Tests for one-factor sweep values."""

    def test_serializes_default_and_ordered_values(self) -> None:
        """The manifest representation preserves the configured order."""
        sweep = Sweep(default=10, values=(3, 10, 30))

        assert sweep.to_dict() == {"default": 10, "values": [3, 10, 30]}

    @pytest.mark.parametrize(
        ("default", "values", "exception", "message"),
        [
            (1, (), ValueError, "nonempty"),
            (1, (1.0,), TypeError, "same numeric type"),
            (1, (0,), ValueError, "positive"),
            (1.0, (float("inf"),), ValueError, "finite"),
            (1, (1, 1), ValueError, "unique"),
        ],
    )
    def test_rejects_invalid_values(
        self,
        default: int | float,
        values: tuple[int | float, ...],
        exception: type[Exception],
        message: str,
    ) -> None:
        """A sweep requires a nonempty sequence of compatible positive values."""
        with pytest.raises(exception, match=message):
            Sweep(default=default, values=values)


class TestRecoveryDesign:
    """Tests for recovery-study configuration and expansion."""

    def test_sample_count_sweep_holds_other_factors_fixed(self) -> None:
        """Only sample count changes across its one-factor sweep."""
        design = RecoveryDesign(
            n_samples=Sweep(1_000, (100, 1_000, 10_000)),
        )

        actual = recovery_conditions(design, sweep="n_samples")

        assert tuple(condition.n_samples for condition in actual) == (
            100,
            1_000,
            10_000,
        )
        assert all(condition.group_dims == (30, 30) for condition in actual)
        assert all(condition.generating_latent_dim == 3 for condition in actual)
        assert all(condition.signal_to_noise_ratio == 1.0 for condition in actual)
        assert tuple(condition.value_index for condition in actual) == (0, 1, 2)

    def test_group_count_sweep_holds_total_observation_dim_fixed(self) -> None:
        """More groups partition rather than enlarge the observation space."""
        design = RecoveryDesign(
            n_groups=Sweep(2, (1, 2, 3, 5, 6, 10, 15, 30)),
            group_count_total_observation_dim=30,
        )

        actual = recovery_conditions(design, sweep="n_groups")

        assert tuple(condition.group_dims for condition in actual) == (
            (30,),
            (15, 15),
            (10, 10, 10),
            (6,) * 5,
            (5,) * 6,
            (3,) * 10,
            (2,) * 15,
            (1,) * 30,
        )
        assert all(condition.observation_dim == 30 for condition in actual)
        assert tuple(condition.n_groups for condition in actual) == (
            1,
            2,
            3,
            5,
            6,
            10,
            15,
            30,
        )

    @pytest.mark.parametrize(
        ("sweep", "expected"),
        [
            ("observation_dim_per_group", (3, 5, 10, 20, 30, 50, 100)),
            ("generating_latent_dim", (1, 2, 3, 5, 10, 20, 30)),
            ("signal_to_noise_ratio", (0.03, 0.1, 0.3, 1.0, 3.0, 10.0, 30.0)),
        ],
    )
    def test_other_sweeps_preserve_value_order(
        self,
        sweep: str,
        expected: tuple[int, ...] | tuple[float, ...],
    ) -> None:
        """Condition expansion follows each sweep's configured ordering."""
        actual = recovery_conditions(RecoveryDesign(), sweep=sweep)

        if sweep == "observation_dim_per_group":
            values = tuple(condition.group_dims[0] for condition in actual)
        else:
            values = tuple(getattr(condition, sweep) for condition in actual)
        assert values == expected

    def test_rejects_indivisible_group_count(self) -> None:
        """Every group-count condition must use equal integer group dimensions."""
        with pytest.raises(ValueError, match="divide"):
            RecoveryDesign(
                n_groups=Sweep(2, (1, 4)),
                group_count_total_observation_dim=30,
            )

    def test_serializes_as_manifest_configuration(self) -> None:
        """The complete design uses only JSON-compatible values."""
        actual = RecoveryDesign().to_dict()

        assert actual["n_samples"] == {
            "default": 1_000,
            "values": [100, 300, 1_000, 3_000, 10_000, 30_000, 100_000],
        }
        assert actual["group_count_total_observation_dim"] == 30
        assert "base_seed" not in actual
        json.dumps(actual)


class TestDimensionalityDesign:
    """Tests for dimensionality-study configuration and expansion."""

    def test_expands_complete_factorial_grid(self) -> None:
        """Every sample count is paired with every signal-to-noise ratio."""
        design = DimensionalityDesign(
            n_samples=(100, 1_000),
            signal_to_noise_ratio=(0.3, 1.0, 3.0),
        )

        actual = dimensionality_conditions(design)

        assert tuple(
            (condition.n_samples, condition.signal_to_noise_ratio)
            for condition in actual
        ) == (
            (100, 0.3),
            (100, 1.0),
            (100, 3.0),
            (1_000, 0.3),
            (1_000, 1.0),
            (1_000, 3.0),
        )
        assert tuple(
            (
                condition.sample_count_index,
                condition.signal_to_noise_ratio_index,
            )
            for condition in actual
        ) == ((0, 0), (0, 1), (0, 2), (1, 0), (1, 1), (1, 2))

    def test_conditions_include_complete_fixed_configuration(self) -> None:
        """Each grid point can be interpreted without consulting its design."""
        design = DimensionalityDesign(
            group_dims=(40,),
            generating_latent_dim=8,
            fitted_latent_dim=15,
        )

        condition = dimensionality_conditions(design)[0]

        assert condition.group_dims == (40,)
        assert condition.generating_latent_dim == 8
        assert condition.fitted_latent_dim == 15

    @pytest.mark.parametrize(
        ("changes", "message"),
        [
            ({"n_samples": ()}, "positive"),
            ({"signal_to_noise_ratio": (0.0,)}, "positive"),
            ({"n_samples": (100, 100)}, "unique"),
            ({"signal_to_noise_ratio": (1.0, 1.0)}, "unique"),
            ({"group_dims": ()}, "positive"),
            ({"group_dims": (25, 25)}, "requires one group"),
            ({"generating_latent_dim": 0}, "positive"),
            (
                {"generating_latent_dim": 10, "fitted_latent_dim": 10},
                "exceed",
            ),
            ({"n_repetitions": 0}, "positive"),
            ({"shared_variance_threshold": 0.0}, "finite"),
            ({"signal_to_noise_ratio_threshold": -1.0}, "nonnegative"),
            ({"analysis_method": "unsupported"}, "analysis_method"),
            ({"base_seed": -1}, "nonnegative"),
        ],
    )
    def test_rejects_invalid_design(
        self,
        changes: dict[str, object],
        message: str,
    ) -> None:
        """Invalid dimensions, counts, or signal levels fail clearly."""
        with pytest.raises(ValueError, match=message):
            DimensionalityDesign(**changes)

    def test_serializes_as_manifest_configuration(self) -> None:
        """The complete design uses only JSON-compatible values."""
        design = DimensionalityDesign()
        actual = design.to_dict()

        assert actual["group_dims"] == [50]
        assert actual["generating_latent_dim"] == 10
        assert actual["fitted_latent_dim"] == 20
        assert actual["n_repetitions"] == 20
        assert actual["shared_variance_threshold"] == 0.02
        assert actual["signal_to_noise_ratio_threshold"] == 0.001
        assert actual["analysis_method"] == "posterior_predictive"
        assert "base_seed" not in actual
        json.dumps(actual)
