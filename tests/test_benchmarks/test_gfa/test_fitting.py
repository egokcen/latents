"""Tests for fitting individual GFA benchmark conditions."""

import pytest
import torch

from benchmarks._common.design import Sweep
from benchmarks.gfa.dimensionality.design import DimensionalityDesign
from benchmarks.gfa.recovery.design import RecoveryDesign
from benchmarks.gfa.dimensionality.simulation import simulate_dimensionality_grid
from benchmarks.gfa.fitting import GFAConditionFit, fit_condition
from benchmarks.gfa.recovery.simulation import simulate_recovery_sweep
from latents.gfa.fitting.solvers import CAVI


def _recovery_simulation(*, dtype: torch.dtype = torch.float64):
    """Construct one compact recovery simulation."""
    design = RecoveryDesign(
        n_samples=Sweep(8, (8,)),
        observation_dim_per_group=Sweep(3, (3,)),
        generating_latent_dim=Sweep(2, (2,)),
        n_groups=Sweep(2, (2,)),
        signal_to_noise_ratio=Sweep(1.0, (1.0,)),
        group_count_total_observation_dim=6,
        n_repetitions=1,
        held_out_n_samples=4,
        base_seed=10,
    )
    return simulate_recovery_sweep(
        design,
        sweep="n_samples",
        repetition=0,
        dtype=dtype,
    )[0]


def _dimensionality_simulation():
    """Construct one compact overcomplete dimensionality simulation."""
    design = DimensionalityDesign(
        n_samples=(8,),
        signal_to_noise_ratio=(1.0,),
        group_dims=(6,),
        generating_latent_dim=2,
        fitted_latent_dim=4,
        n_repetitions=1,
        base_seed=20,
    )
    return simulate_dimensionality_grid(design, repetition=0)[0]


def _solver(*, max_iterations: int = 2) -> CAVI:
    """Construct a short deterministic solver for fitting tests."""
    return CAVI(
        max_iterations=max_iterations,
        relative_tolerance=0.0,
        absolute_tolerance=0.0,
    )


class TestFitCondition:
    """Tests for the benchmark fitting boundary."""

    def test_fits_recovery_condition_at_generating_dimensionality(self) -> None:
        """Recovery fitting uses the known generating latent dimensionality."""
        simulation = _recovery_simulation()

        actual = fit_condition(
            simulation,
            solver=_solver(),
            generator=torch.Generator().manual_seed(1),
        )

        assert isinstance(actual, GFAConditionFit)
        assert actual.simulation is simulation
        assert actual.model.is_fitted
        assert actual.model.group_layout.dims == (3, 3)
        assert actual.model.latent_dim == 2
        assert actual.result.training_posterior.mean.shape == (8, 2)
        assert actual.result.status.stop_reason == "max_iterations"
        assert actual.result.status.completed_iterations == 2
        assert actual.result.history.elbo.shape == (3,)

    def test_fits_dimensionality_condition_with_overcomplete_model(self) -> None:
        """Dimensionality fitting uses the configured larger latent space."""
        simulation = _dimensionality_simulation()

        actual = fit_condition(
            simulation,
            solver=_solver(max_iterations=1),
            generator=torch.Generator().manual_seed(2),
        )

        assert actual.model.latent_dim == 4
        assert actual.result.training_posterior.mean.shape == (8, 4)
        assert actual.result.status.completed_iterations == 1

    def test_preserves_simulation_dtype_and_device(self) -> None:
        """The fitted model follows the training tensor's numerical options."""
        simulation = _recovery_simulation(dtype=torch.float32)

        actual = fit_condition(
            simulation,
            solver=_solver(max_iterations=1),
            generator=torch.Generator().manual_seed(3),
        )

        assert actual.model.dtype == torch.float32
        assert actual.model.device.type == "cpu"
        assert actual.result.history.elbo.dtype == torch.float32

    def test_initialization_generator_reproduces_fit(self) -> None:
        """Recreating the initialization stream reproduces the fit trajectory."""
        simulation = _recovery_simulation()

        first = fit_condition(
            simulation,
            solver=_solver(),
            generator=torch.Generator().manual_seed(4),
        )
        second = fit_condition(
            simulation,
            solver=_solver(),
            generator=torch.Generator().manual_seed(4),
        )

        torch.testing.assert_close(
            first.result.history.elbo,
            second.result.history.elbo,
            rtol=0,
            atol=0,
        )
        torch.testing.assert_close(
            first.result.training_posterior.mean,
            second.result.training_posterior.mean,
            rtol=0,
            atol=0,
        )
        torch.testing.assert_close(
            first.model.observation_posterior.loading.mean,
            second.model.observation_posterior.loading.mean,
            rtol=0,
            atol=0,
        )

    def test_new_initialization_changes_fit_without_mutating_simulation(self) -> None:
        """Initialization affects fitting but leaves generated data unchanged."""
        simulation = _recovery_simulation()
        observations_before = simulation.training.observations.clone()

        first = fit_condition(
            simulation,
            solver=_solver(max_iterations=1),
            generator=torch.Generator().manual_seed(5),
        )
        second = fit_condition(
            simulation,
            solver=_solver(max_iterations=1),
            generator=torch.Generator().manual_seed(6),
        )

        assert not torch.equal(first.result.history.elbo, second.result.history.elbo)
        torch.testing.assert_close(
            simulation.training.observations,
            observations_before,
            rtol=0,
            atol=0,
        )

    @pytest.mark.parametrize(
        ("argument", "value", "message"),
        [
            ("simulation", object(), "simulation"),
            ("solver", object(), "solver"),
            ("generator", object(), "generator"),
        ],
    )
    def test_rejects_incompatible_arguments(
        self,
        argument: str,
        value: object,
        message: str,
    ) -> None:
        """The fitting boundary rejects incompatible workflow objects."""
        arguments = {
            "simulation": _recovery_simulation(),
            "solver": _solver(max_iterations=1),
            "generator": torch.Generator().manual_seed(7),
        }
        arguments[argument] = value

        with pytest.raises(TypeError, match=message):
            fit_condition(**arguments)
