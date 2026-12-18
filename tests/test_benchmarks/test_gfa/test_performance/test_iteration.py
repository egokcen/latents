"""Check that the timed numerical iterations match the public solver."""

import pytest
import torch

from benchmarks.gfa.performance.iteration import (
    bind_numerical_iteration,
    run_iteration_block,
)
from benchmarks.gfa.performance.workloads import simulate_observations
from latents.data import GroupLayout
from latents.gfa import GFAModel
from latents.gfa.fitting._variational_parameters import (
    GFAVariationalParameters,
    extract_variational_parameters,
)
from latents.gfa.fitting.initialization import initialize_gfa_variational_state
from latents.gfa.fitting.solvers import CAVI, GFACAVISolverState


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
    iteration = bind_numerical_iteration(
        observations, prior, solver.minimum_private_variance_fraction
    )
    initial_parameters = extract_variational_parameters(initial)

    parameters, elbo = run_iteration_block(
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
