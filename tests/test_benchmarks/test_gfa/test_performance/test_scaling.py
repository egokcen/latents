"""Tests for workload pairing in the scaling study."""

from dataclasses import replace

import pytest
import torch

from benchmarks.gfa.performance.design import ScalingCase
from benchmarks.gfa.performance.scaling import _scaling_observations
from benchmarks.gfa.performance.workloads import GFAWorkload
from latents.data import GroupLayout

_SOURCE_LAYOUT = GroupLayout((4, 4))
_BASELINE = ScalingCase("baseline", GFAWorkload(4, (2, 2), 2))


@pytest.fixture
def source_observations() -> torch.Tensor:
    """Give each source row and column distinguishable values."""
    return torch.arange(48, dtype=torch.float64).reshape(6, _SOURCE_LAYOUT.dim)


class TestScalingObservations:
    """Check which observations are shared across the four sweeps."""

    def test_sample_sweep_shares_the_leading_rows(
        self, source_observations: torch.Tensor
    ) -> None:
        """The smaller dataset is the leading sample subset of the larger one."""
        larger_case = ScalingCase("n_samples", replace(_BASELINE.workload, n_samples=6))
        smaller, larger = _scaling_observations(
            (_BASELINE, larger_case), source_observations, _SOURCE_LAYOUT
        )

        torch.testing.assert_close(smaller, larger[: _BASELINE.workload.n_samples])

    @pytest.fixture
    def feature_sweep_observations(
        self, source_observations: torch.Tensor
    ) -> tuple[torch.Tensor, ...]:
        """Prepare two feature counts from the same generating groups."""
        wider_case = ScalingCase(
            "observation_dim", replace(_BASELINE.workload, group_dims=(3, 3))
        )
        return _scaling_observations(
            (_BASELINE, wider_case), source_observations, _SOURCE_LAYOUT
        )

    def test_feature_sweep_takes_leading_columns_within_each_group(
        self,
        source_observations: torch.Tensor,
        feature_sweep_observations: tuple[torch.Tensor, ...],
    ) -> None:
        """Changing total features takes a prefix from each generating group."""
        smaller, larger = feature_sweep_observations

        # The source groups start at columns 0 and 4. Both cases use four rows.
        torch.testing.assert_close(smaller, source_observations[:4, [0, 1, 4, 5]])
        torch.testing.assert_close(larger, source_observations[:4, [0, 1, 2, 4, 5, 6]])

    def test_feature_sweep_prepares_contiguous_inputs(
        self, feature_sweep_observations: tuple[torch.Tensor, ...]
    ) -> None:
        """All feature counts have the same contiguous memory layout."""
        assert all(
            observations.is_contiguous() for observations in feature_sweep_observations
        )

    @pytest.mark.parametrize(
        "case",
        [
            ScalingCase(
                "fitted_latent_dim", replace(_BASELINE.workload, fitted_latent_dim=3)
            ),
            ScalingCase("n_groups", replace(_BASELINE.workload, group_dims=(4,))),
        ],
        ids=["fitted-latent-dimension", "group-count"],
    )
    def test_model_sweep_reuses_the_baseline_tensor(
        self, source_observations: torch.Tensor, case: ScalingCase
    ) -> None:
        """Changing the fitted model keeps the observations identical."""
        baseline, varied = _scaling_observations(
            (_BASELINE, case), source_observations, _SOURCE_LAYOUT
        )

        assert varied is baseline
