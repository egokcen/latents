"""Tests for workload pairing and numerical iteration in the scaling study."""

from dataclasses import replace

import pytest
import torch

from benchmarks.gfa.performance.design import ScalingCase
from benchmarks.gfa.performance.scaling import (
    _bind_numerical_iteration,
    _run_iteration_block,
    _scaling_observations,
)
from benchmarks.gfa.performance.workloads import GFAWorkload, simulate_observations
from latents.data import GroupLayout
from latents.gfa import GFAModel
from latents.gfa.fitting._variational_parameters import (
    GFAVariationalParameters,
    extract_variational_parameters,
)
from latents.gfa.fitting.initialization import initialize_gfa_variational_state
from latents.gfa.fitting.solvers import CAVI, GFACAVISolverState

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


@pytest.fixture(scope="module")
def numerical_iteration_comparison() -> tuple[
    GFAVariationalParameters, torch.Tensor, GFACAVISolverState
]:
    """Run the benchmark block and solver from the same small initialization."""
    layout = GroupLayout((2, 3))
    observations = simulate_observations(
        12, layout, generating_latent_dim=2, signal_to_noise_ratio=1.0, seed=17
    )
    prior = GFAModel(group_layout=layout, latent_dim=3, dtype=observations.dtype).prior
    initial = initialize_gfa_variational_state(
        observations, prior, generator=torch.Generator().manual_seed(23)
    )
    # A floor at 90% of the sample variance makes the noise bound active.
    solver = CAVI(max_iterations=2, minimum_private_variance_fraction=0.9)
    iteration = _bind_numerical_iteration(
        observations, prior, solver.minimum_private_variance_fraction
    )
    initial_parameters = extract_variational_parameters(initial)

    parameters, elbo = _run_iteration_block(
        iteration, initial_parameters, solver.max_iterations
    )
    reference = solver.solve(observations, prior, initial=initial)
    assert reference.status.private_variance_floor_applied
    return parameters, elbo, reference


class TestNumericalIterationBlock:
    """Compare the timed calculation with the solver after two iterations."""

    def test_final_parameters_match_solver(
        self,
        numerical_iteration_comparison: tuple[
            GFAVariationalParameters, torch.Tensor, GFACAVISolverState
        ],
    ) -> None:
        """Successive numerical updates produce the solver's fitted parameters."""
        parameters, _, reference = numerical_iteration_comparison
        expected = extract_variational_parameters(reference.variational_state)

        torch.testing.assert_close(parameters, expected)

    def test_final_objective_matches_solver(
        self,
        numerical_iteration_comparison: tuple[
            GFAVariationalParameters, torch.Tensor, GFACAVISolverState
        ],
    ) -> None:
        """The reported objective is from the end of the measured block."""
        _, elbo, reference = numerical_iteration_comparison

        torch.testing.assert_close(elbo, reference.history.elbo[-1])
