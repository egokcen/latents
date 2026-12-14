"""Tests for performance study designs and case expansion."""

from dataclasses import replace

import pytest

from benchmarks._common.design import Sweep
from benchmarks.gfa.performance.design import (
    ScalingDesign,
    fit_timing_cases,
    scaling_cases,
)
from benchmarks.gfa.performance.workloads import GFAWorkload

_SWEEPS = ("n_samples", "observation_dim", "fitted_latent_dim", "n_groups")


def test_fit_timing_reuses_the_scaling_baseline() -> None:
    """The reference workload has the same dimensions in both studies."""
    baseline = next(
        case for case in fit_timing_cases() if case.name == "scaling_baseline"
    )

    assert baseline.workload == scaling_cases(ScalingDesign())[0].workload


@pytest.fixture
def design() -> ScalingDesign:
    """Use small sweeps with uneven group sizes and repeated baseline values."""
    return ScalingDesign(
        n_samples=Sweep(8, (4, 8, 12)),
        observation_dim=Sweep(5, (3, 5, 9)),
        fitted_latent_dim=Sweep(2, (1, 2, 3)),
        n_groups=Sweep(2, (1, 2, 4)),
        generating_latent_dim=1,
    )


class TestScalingCases:
    """Check that the workloads vary one dimension at a time."""

    def test_baseline_uses_defaults_once(self, design: ScalingDesign) -> None:
        """The baseline appears once even when all sweeps include its values."""
        expected = GFAWorkload(n_samples=8, group_dims=(3, 2), fitted_latent_dim=2)
        first, *rest = scaling_cases(design)

        assert first.sweep == "baseline"
        assert first.workload == expected
        assert all(case.workload != expected for case in rest)

    @pytest.mark.parametrize("sweep_name", _SWEEPS)
    def test_sweep_preserves_configured_values(
        self, design: ScalingDesign, sweep_name: str
    ) -> None:
        """Each sweep evaluates its values in order, skipping the shared baseline."""
        sweep = getattr(design, sweep_name)
        actual_values = tuple(
            getattr(case.workload, sweep_name)
            for case in scaling_cases(design)
            if case.sweep == sweep_name
        )

        assert actual_values == tuple(
            value for value in sweep.values if value != sweep.default
        )

    def test_sweeps_change_only_their_own_dimension(
        self, design: ScalingDesign
    ) -> None:
        """Changing one factor preserves the other three workload dimensions."""
        baseline, *varied = scaling_cases(design)

        for case in varied:
            changes = {
                dim
                for dim in _SWEEPS
                if getattr(case.workload, dim) != getattr(baseline.workload, dim)
            }
            assert changes == {case.sweep}, case

    def test_observed_features_are_balanced_across_groups(
        self, design: ScalingDesign
    ) -> None:
        """Group widths differ by at most one feature, even at uneven totals."""
        for case in scaling_cases(design):
            group_dims = case.workload.group_dims
            assert max(group_dims) - min(group_dims) <= 1, case


class TestScalingDesignValidation:
    """Reject settings that would produce unusable scaling workloads."""

    def test_rejects_noninteger_dimension_sweep(self, design: ScalingDesign) -> None:
        """Even integer-valued floats cannot specify workload dimensions."""
        with pytest.raises(TypeError, match="fitted_latent_dim"):
            replace(design, fitted_latent_dim=Sweep(2.0, (1.0, 3.0)))

    def test_rejects_a_single_sample(self, design: ScalingDesign) -> None:
        """The initializer requires at least two observations per workload."""
        with pytest.raises(ValueError, match="n_samples"):
            replace(design, n_samples=Sweep(8, (1, 12)))

    @pytest.mark.parametrize(
        ("sweep_name", "sweep"),
        [("observation_dim", Sweep(5, (1, 5))), ("n_groups", Sweep(2, (2, 6)))],
        ids=["too-few-observed-features", "too-many-groups"],
    )
    def test_rejects_empty_groups(
        self, design: ScalingDesign, sweep_name: str, sweep: Sweep[int]
    ) -> None:
        """Every group must have a feature throughout both layout sweeps."""
        with pytest.raises(ValueError, match=sweep_name):
            replace(design, **{sweep_name: sweep})
