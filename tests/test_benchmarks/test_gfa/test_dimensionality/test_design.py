"""Tests for the group factor analysis dimensionality design."""

import json

import pytest

from benchmarks.gfa.dimensionality.design import (
    DimensionalityDesign,
    dimensionality_conditions,
)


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
            ({"signal_to_noise_ratio": (float("inf"),)}, "finite"),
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

    def test_rejects_integer_signal_to_noise_ratio(self) -> None:
        """The signal-to-noise grid requires floats."""
        with pytest.raises(TypeError, match="tuple of floats"):
            DimensionalityDesign(signal_to_noise_ratio=(1,))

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
