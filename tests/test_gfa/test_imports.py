"""Test the public Group Factor Analysis import paths."""


def test_gfa_namespace_exports_model():
    """The GFA namespace should provide the primary model interface."""
    from latents import gfa
    from latents.gfa import GFAModel

    assert gfa.GFAModel is GFAModel
    assert gfa.__all__ == ["GFAModel"]


def test_model_namespace_exports_model():
    """The model package should provide the primary model interface."""
    from latents.gfa import model
    from latents.gfa.model import GFAModel

    assert model.GFAModel is GFAModel


def test_analysis_imports():
    """Analysis tools should be directly importable from their module."""
    from latents.gfa.analysis import (
        DimensionalityResult,
        analyze_dimensionality,
        group_noise_variance,
        shared_variance_fraction,
        signal_to_noise_ratio,
        significant_latent_mask,
        total_variance_fraction,
    )

    assert all(
        callable(public_object)
        for public_object in (
            DimensionalityResult,
            analyze_dimensionality,
            group_noise_variance,
            shared_variance_fraction,
            signal_to_noise_ratio,
            significant_latent_mask,
            total_variance_fraction,
        )
    )


def test_prediction_imports():
    """Prediction tools should be directly importable from their module."""
    from latents.gfa.prediction import (
        PredictionMetrics,
        leave_group_out_predictive_performance,
        predict_group,
        predict_leave_group_out,
        prediction_metrics,
    )

    assert all(
        callable(public_object)
        for public_object in (
            PredictionMetrics,
            leave_group_out_predictive_performance,
            predict_group,
            predict_leave_group_out,
            prediction_metrics,
        )
    )


def test_simulation_namespace_exports_complete_workflow():
    """The simulation package should expose generation and persistence tools."""
    from latents.gfa import simulation
    from latents.gfa.simulation import (
        GFASimulationConfiguration,
        GFASimulationResult,
        load_simulation_recipe,
        load_simulation_result,
        save_simulation_recipe,
        save_simulation_result,
        simulate,
    )

    expected_exports = {
        "GFASimulationConfiguration": GFASimulationConfiguration,
        "GFASimulationResult": GFASimulationResult,
        "load_simulation_recipe": load_simulation_recipe,
        "load_simulation_result": load_simulation_result,
        "save_simulation_recipe": save_simulation_recipe,
        "save_simulation_result": save_simulation_result,
        "simulate": simulate,
    }
    assert simulation.__all__ == list(expected_exports)
    for name, public_object in expected_exports.items():
        assert getattr(simulation, name) is public_object


def test_callback_namespace_exports_callback_interfaces():
    """The callback package should expose its user-facing callback classes."""
    from latents.gfa import callbacks
    from latents.gfa.callbacks import (
        CheckpointCallback,
        GFACAVICallback,
        GFACAVICallbackContext,
        LoggingCallback,
        ProgressCallback,
    )

    expected_exports = {
        "CheckpointCallback": CheckpointCallback,
        "GFACAVICallback": GFACAVICallback,
        "GFACAVICallbackContext": GFACAVICallbackContext,
        "LoggingCallback": LoggingCallback,
        "ProgressCallback": ProgressCallback,
    }
    assert callbacks.__all__ == list(expected_exports)
    for name, public_object in expected_exports.items():
        assert getattr(callbacks, name) is public_object


def test_solver_namespace_exports_solver_interfaces():
    """The solver package should expose configuration, execution, and state."""
    from latents.gfa.fitting import solvers
    from latents.gfa.fitting.solvers import (
        CAVI,
        GFACAVIConfiguration,
        GFACAVISolverState,
    )

    assert solvers.CAVI is CAVI
    assert solvers.GFACAVIConfiguration is GFACAVIConfiguration
    assert solvers.GFACAVISolverState is GFACAVISolverState


def test_checkpoint_namespace_exports_checkpoint():
    """The checkpoint package should expose its persistence object."""
    from latents.gfa.fitting import checkpoint
    from latents.gfa.fitting.checkpoint import GFACAVICheckpoint

    assert checkpoint.GFACAVICheckpoint is GFACAVICheckpoint
