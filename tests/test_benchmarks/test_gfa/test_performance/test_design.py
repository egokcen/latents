"""Tests for performance study designs and case expansion."""

from dataclasses import replace

import pytest
import torch

from benchmarks._common.design import Sweep
from benchmarks.gfa.performance.design import (
    ExecutionCase,
    ScalingDesign,
    crossover_workloads,
    execution_cases,
    execution_workloads,
    fit_timing_cases,
    named_execution_workloads,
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


class TestExecutionWorkloads:
    """Check that both views of the execution study share workloads."""

    def test_crossover_varies_both_data_dimensions(self) -> None:
        """Every sample count is paired with every observed dimensionality."""
        cases = crossover_workloads()
        sizes = {(case.n_samples, case.observation_dim) for case in cases}
        sample_counts = {n_samples for n_samples, _ in sizes}
        observation_dims = {observation_dim for _, observation_dim in sizes}

        assert len(sample_counts) > 1
        assert len(observation_dims) > 1
        assert len(sizes) == len(sample_counts) * len(observation_dims)

    def test_crossover_keeps_the_fitted_dimensions_fixed(self) -> None:
        """The grid keeps the baseline latent width and balanced grouping."""
        baseline = named_execution_workloads()["scaling_baseline"]
        for workload in crossover_workloads():
            assert workload.fitted_latent_dim == baseline.fitted_latent_dim
            assert workload.n_groups == baseline.n_groups
            assert max(workload.group_dims) - min(workload.group_dims) <= 1

    def test_overlapping_workloads_are_listed_once(self) -> None:
        """The named and crossover views can look up a common measurement."""
        named = named_execution_workloads()
        crossover = set(crossover_workloads())
        workloads = execution_workloads()

        assert crossover.intersection(named.values()) == {
            named["scaling_baseline"],
            named["more_samples"],
        }
        assert set(workloads) == crossover.union(named.values())
        assert len(workloads) == len(set(workloads))


class TestExecutionCases:
    """Check which execution settings apply to each workload."""

    def test_devices_and_precisions(self) -> None:
        """Both devices cover the grid in double precision and named cases in both."""
        cases = execution_cases()
        named_workloads = set(named_execution_workloads().values())
        expected = {
            (workload, device, dtype)
            for dtype, workloads in (
                (torch.float32, named_workloads),
                (torch.float64, named_workloads.union(crossover_workloads())),
            )
            for workload in workloads
            for device in ("cpu", "cuda")
        }
        measured = [
            (case.workload, case.device, case.dtype)
            for case in cases
            if case.num_threads == 8 and case.mode == "eager"
        ]

        assert set(measured) == expected
        assert len(measured) == len(expected)

    def test_single_thread_cases(self) -> None:
        """One-thread timings use eager CPU double precision on three workloads."""
        named = named_execution_workloads()
        single_thread_cases = tuple(
            case for case in execution_cases() if case.num_threads != 8
        )

        assert set(single_thread_cases) == {
            ExecutionCase(named[name], "cpu", torch.float64, 1)
            for name in ("gallery_sized", "scaling_baseline", "latent_heavy")
        }
        assert len(single_thread_cases) == 3

    def test_compiled_cases_match_eight_thread_eager_cases(self) -> None:
        """The main comparison pairs both modes at each device and precision."""
        cases = execution_cases()
        # Each eight-thread eager case should have a compiled counterpart with
        # the same workload, device, and precision.
        expected_compiled = {
            replace(case, mode="compiled")
            for case in cases
            if case.num_threads == 8 and case.mode == "eager"
        }
        compiled = [case for case in cases if case.mode == "compiled"]

        assert set(compiled) == expected_compiled
        # Set equality alone allows duplicate entries in the case list.
        assert len(compiled) == len(expected_compiled)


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
