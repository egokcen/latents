"""Tests for GFA benchmark recovery and prediction metrics."""

from dataclasses import replace

import pytest
import torch
from torch.testing import assert_close

from benchmarks._common.metrics import (
    relative_l2_error,
    subspace_omission_error,
    symmetric_subspace_error,
)
from benchmarks.gfa.design import (
    DimensionalityDesign,
    RecoveryDesign,
    Sweep,
)
from benchmarks.gfa.fitting import GFAConditionFit, fit_condition
from benchmarks.gfa.recovery.metrics import (
    held_out_prediction_metrics,
    recovery_limits,
    recovery_metrics,
)
from benchmarks.gfa.dimensionality.simulation import simulate_dimensionality_grid
from benchmarks.gfa.recovery.simulation import (
    RecoveryConditionSimulation,
    simulate_recovery_sweep,
)
from latents.gfa.fitting.solvers import CAVI
from latents.gfa.prediction import (
    leave_group_out_predictive_performance,
    prediction_metrics,
)
from latents.observation.gaussian import GaussianObservationParams, conditional_mean
from latents.state import StaticLatentPosterior


def _solver() -> CAVI:
    """Construct a short deterministic solver for metric tests."""
    return CAVI(
        max_iterations=2,
        relative_tolerance=0.0,
        absolute_tolerance=0.0,
    )


def _recovery_fit(
    *,
    n_groups: int = 2,
    dtype: torch.dtype = torch.float64,
) -> GFAConditionFit:
    """Fit one compact recovery-study condition."""
    design = RecoveryDesign(
        n_samples=Sweep(8, (8,)),
        observation_dim_per_group=Sweep(3, (3,)),
        generating_latent_dim=Sweep(2, (2,)),
        n_groups=Sweep(n_groups, (n_groups,)),
        signal_to_noise_ratio=Sweep(1.0, (1.0,)),
        group_count_total_observation_dim=3 * n_groups,
        n_repetitions=1,
        held_out_n_samples=4,
        base_seed=30,
    )
    simulation = simulate_recovery_sweep(
        design,
        sweep="n_samples",
        repetition=0,
        dtype=dtype,
    )[0]
    return fit_condition(
        simulation,
        solver=_solver(),
        generator=torch.Generator().manual_seed(31),
    )


def _dimensionality_fit() -> GFAConditionFit:
    """Fit one compact dimensionality-study condition."""
    design = DimensionalityDesign(
        n_samples=(8,),
        signal_to_noise_ratio=(1.0,),
        group_dims=(6,),
        generating_latent_dim=2,
        fitted_latent_dim=3,
        n_repetitions=1,
        base_seed=40,
    )
    simulation = simulate_dimensionality_grid(design, repetition=0)[0]
    return fit_condition(
        simulation,
        solver=_solver(),
        generator=torch.Generator().manual_seed(41),
    )


def _simulation_with_known_parameters(
    *,
    n_groups: int,
    dtype: torch.dtype = torch.float64,
) -> RecoveryConditionSimulation:
    """Construct a one-latent simulation with unit loadings and noise variance."""
    design = RecoveryDesign(
        n_samples=Sweep(4, (4,)),
        observation_dim_per_group=Sweep(1, (1,)),
        generating_latent_dim=Sweep(1, (1,)),
        n_groups=Sweep(n_groups, (n_groups,)),
        signal_to_noise_ratio=Sweep(1.0, (1.0,)),
        group_count_total_observation_dim=n_groups,
        n_repetitions=1,
        held_out_n_samples=4,
        base_seed=20,
    )
    simulation = simulate_recovery_sweep(
        design,
        sweep="n_samples",
        repetition=0,
        dtype=dtype,
    )[0]
    parameters = simulation.generating_model.parameters
    known_parameters = replace(
        parameters,
        params=GaussianObservationParams(
            loading=torch.ones(n_groups, 1, dtype=dtype),
            offset=torch.zeros(n_groups, dtype=dtype),
            noise_precision=torch.ones(n_groups, dtype=dtype),
        ),
    )
    return replace(
        simulation,
        generating_model=replace(
            simulation.generating_model,
            parameters=known_parameters,
        ),
    )


@pytest.fixture(scope="module")
def recovery_fit() -> GFAConditionFit:
    """Provide one immutable recovery fit shared by metric tests."""
    return _recovery_fit()


@pytest.fixture(scope="module")
def dimensionality_fit() -> GFAConditionFit:
    """Provide one immutable dimensionality fit for validation tests."""
    return _dimensionality_fit()


class TestRecoveryMetrics:
    """Test composition of GFA-specific recovery quantities."""

    def test_uses_generating_and_fitted_parameter_summaries(
        self,
        recovery_fit: GFAConditionFit,
    ) -> None:
        """Parameter metrics compare generating values with posterior means."""
        generating_params = recovery_fit.simulation.generating_model.parameters.params
        fitted_params = recovery_fit.model.observation_posterior.mean_parameters

        actual = recovery_metrics(recovery_fit)

        assert_close(
            actual.loading_subspace_omission_error,
            subspace_omission_error(
                generating_params.loading,
                fitted_params.loading,
            ),
        )
        assert_close(
            actual.loading_subspace_symmetric_error,
            symmetric_subspace_error(
                generating_params.loading,
                fitted_params.loading,
            ),
        )
        assert_close(
            actual.offset_relative_error,
            relative_l2_error(generating_params.offset, fitted_params.offset),
        )
        # Both precisions are converted to the corresponding variance scale.
        assert_close(
            actual.noise_variance_relative_error,
            relative_l2_error(
                generating_params.noise_precision.reciprocal(),
                fitted_params.noise_precision.reciprocal(),
            ),
        )

    def test_aligns_ard_variances_using_training_latents(
        self,
        recovery_fit: GFAConditionFit,
    ) -> None:
        """Latent correlation matching determines fitted ARD column order."""
        generating_latents = recovery_fit.simulation.training.latent_variables
        # Estimated columns correspond to generating columns [1, 0], with the
        # first estimate sign-reversed to exercise sign-invariant matching.
        fitted_latents = torch.stack(
            (-generating_latents[:, 1], generating_latents[:, 0]),
            dim=-1,
        )
        training_posterior = StaticLatentPosterior(
            mean=fitted_latents,
            covariance_cholesky=torch.eye(
                2,
                dtype=fitted_latents.dtype,
                device=fitted_latents.device,
            ),
        )
        permuted_fit = GFAConditionFit(
            simulation=recovery_fit.simulation,
            model=recovery_fit.model,
            result=replace(
                recovery_fit.result,
                training_posterior=training_posterior,
            ),
        )
        generating_ard = recovery_fit.simulation.generating_model.parameters.ard
        fitted_ard_mean = recovery_fit.model.observation_posterior.ard.mean

        actual = recovery_metrics(permuted_fit)

        expected = relative_l2_error(
            generating_ard.reciprocal(),
            fitted_ard_mean.reciprocal()[:, [1, 0]],
        )
        assert_close(actual.ard_variance_relative_error, expected)

    def test_constructs_denoised_signals_from_paired_means(
        self,
        recovery_fit: GFAConditionFit,
    ) -> None:
        """Denoised recovery pairs each loading matrix with its latent values."""
        simulation = recovery_fit.simulation
        generating_signal = conditional_mean(
            simulation.training.latent_variables,
            simulation.generating_model.parameters.params,
        )
        fitted_signal = conditional_mean(
            recovery_fit.result.training_posterior.mean,
            recovery_fit.model.observation_posterior.mean_parameters,
        )

        actual = recovery_metrics(recovery_fit)

        expected = prediction_metrics(generating_signal, fitted_signal).r2
        assert_close(actual.denoised_signal_r2, expected)

    def test_preserves_float32_dtype_and_device(self) -> None:
        """Every composed metric follows a float32 fit's device and dtype."""
        condition_fit = _recovery_fit(dtype=torch.float32)

        actual = recovery_metrics(condition_fit)

        values = (
            actual.loading_subspace_omission_error,
            actual.loading_subspace_symmetric_error,
            actual.offset_relative_error,
            actual.noise_variance_relative_error,
            actual.ard_variance_relative_error,
            actual.denoised_signal_r2,
        )
        assert all(value.dtype == torch.float32 for value in values)
        assert all(value.device == condition_fit.model.device for value in values)

    def test_rejects_dimensionality_study_fit(
        self,
        dimensionality_fit: GFAConditionFit,
    ) -> None:
        """Recovery metrics reject an overcomplete dimensionality-study fit."""
        with pytest.raises(ValueError, match="recovery study"):
            recovery_metrics(dimensionality_fit)


class TestRecoveryLimits:
    """Test population limits derived from generating parameters."""

    def test_matches_two_group_scalar_solution(self) -> None:
        """Two identical scalar groups have manually calculable limits."""
        simulation = _simulation_with_known_parameters(n_groups=2)

        actual = recovery_limits(simulation)

        # With both unit-loading observations, Var(x | y) = 1 / 3. With one
        # source observation, Var(x | y_source) = 1 / 2.
        assert_close(
            actual.denoised_signal_r2,
            torch.tensor(2.0 / 3.0, dtype=torch.float64),
        )
        assert actual.prediction_r2 is not None
        assert_close(
            actual.prediction_r2,
            torch.tensor(1.0 / 4.0, dtype=torch.float64),
        )

    def test_one_group_has_no_prediction_limit(self) -> None:
        """One group retains its signal limit but has no prediction ceiling."""
        simulation = _simulation_with_known_parameters(n_groups=1)

        actual = recovery_limits(simulation)

        assert_close(
            actual.denoised_signal_r2,
            torch.tensor(1.0 / 2.0, dtype=torch.float64),
        )
        assert actual.prediction_r2 is None

    def test_preserves_float32_dtype_and_device(self) -> None:
        """Analytic limits follow the generating parameters' tensor options."""
        simulation = _simulation_with_known_parameters(
            n_groups=2,
            dtype=torch.float32,
        )

        actual = recovery_limits(simulation)

        assert actual.prediction_r2 is not None
        assert actual.denoised_signal_r2.dtype == torch.float32
        assert actual.prediction_r2.dtype == torch.float32
        assert (
            actual.denoised_signal_r2.device == simulation.training.observations.device
        )
        assert actual.prediction_r2.device == simulation.training.observations.device


class TestHeldOutPredictionMetrics:
    """Test the recovery study's held-out prediction boundary."""

    def test_uses_held_out_observations(
        self,
        recovery_fit: GFAConditionFit,
    ) -> None:
        """Prediction evaluates held-out rather than training observations."""
        simulation = recovery_fit.simulation
        modified_held_out = replace(
            simulation.held_out,
            observations=simulation.held_out.observations + 2.0,
        )
        modified_simulation = replace(simulation, held_out=modified_held_out)
        modified_fit = GFAConditionFit(
            simulation=modified_simulation,
            model=recovery_fit.model,
            result=recovery_fit.result,
        )

        actual = held_out_prediction_metrics(modified_fit)

        expected = leave_group_out_predictive_performance(
            modified_held_out.observations,
            recovery_fit.model.observation_posterior,
            prediction_group_layout=recovery_fit.model.group_layout,
        )
        assert actual is not None
        assert_close(actual.r2, expected.r2)
        assert_close(actual.mean_squared_error, expected.mean_squared_error)

    def test_one_group_has_no_cross_group_prediction(self) -> None:
        """A one-group fit returns no leave-group-out metrics."""
        condition_fit = _recovery_fit(n_groups=1)

        actual = held_out_prediction_metrics(condition_fit)

        assert actual is None

    def test_rejects_dimensionality_study_fit(
        self,
        dimensionality_fit: GFAConditionFit,
    ) -> None:
        """Held-out prediction rejects a dimensionality-study fit."""
        with pytest.raises(ValueError, match="recovery study"):
            held_out_prediction_metrics(dimensionality_fit)
