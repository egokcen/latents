"""Tests for the group factor analysis recovery design."""

import json

import pytest

from benchmarks._common.design import Sweep
from benchmarks.gfa.recovery.design import RecoveryDesign, recovery_conditions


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

    @pytest.mark.parametrize(
        ("changes", "message"),
        [
            ({"n_samples": Sweep(10.0, (10.0,))}, "n_samples must be an integer"),
            ({"signal_to_noise_ratio": Sweep(1, (1,))}, "must be a float"),
        ],
    )
    def test_rejects_wrong_sweep_numeric_type(
        self, changes: dict[str, Sweep[int] | Sweep[float]], message: str
    ) -> None:
        """Each recovery factor requires the appropriate numeric type."""
        with pytest.raises(TypeError, match=message):
            RecoveryDesign(**changes)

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
