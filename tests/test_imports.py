"""Test the root package and shared public import paths."""

from importlib.metadata import version as get_version


def test_latents_import_and_version():
    """The root package should expose its installed version."""
    import latents

    assert latents.__version__ == get_version("latents")


def test_latents_namespace_exports_current_subpackages():
    """The root namespace should expose supported package areas."""
    import latents
    from latents import data, gfa, observation, plotting, state

    expected_exports = {
        "data": data,
        "gfa": gfa,
        "observation": observation,
        "plotting": plotting,
        "state": state,
    }
    assert latents.__all__ == list(expected_exports)
    for name, public_object in expected_exports.items():
        assert getattr(latents, name) is public_object


def test_data_namespace_exports_group_layout():
    """The data module should expose contiguous group metadata."""
    from latents import data
    from latents.data import GroupLayout

    assert data.GroupLayout is GroupLayout


def test_observation_namespace_exports_probability_families():
    """The observation package should expose implemented model families."""
    from latents import observation
    from latents.observation import gaussian

    assert observation.__all__ == ["gaussian"]
    assert observation.gaussian is gaussian


def test_state_namespace_exports_static_state_types():
    """The state package should expose implemented static-state types."""
    from latents import state
    from latents.state import StaticLatentPosterior, StaticLatentPrior

    assert state.StaticLatentPosterior is StaticLatentPosterior
    assert state.StaticLatentPrior is StaticLatentPrior


def test_plotting_namespace_exports_current_functions():
    """The plotting package should expose its current plotting functions."""
    from latents import plotting
    from latents.plotting import (
        hinton_diagram,
        plot_dimensionalities,
        plot_dims_pairs,
        plot_loading_mask,
        plot_loading_matrix,
        plot_var_exp,
        plot_var_exp_pairs,
    )

    expected_exports = {
        "hinton_diagram": hinton_diagram,
        "plot_dimensionalities": plot_dimensionalities,
        "plot_dims_pairs": plot_dims_pairs,
        "plot_loading_mask": plot_loading_mask,
        "plot_loading_matrix": plot_loading_matrix,
        "plot_var_exp": plot_var_exp,
        "plot_var_exp_pairs": plot_var_exp_pairs,
    }
    for name, public_object in expected_exports.items():
        assert getattr(plotting, name) is public_object


def test_gfa_plotting_namespace_exports_analysis_plots():
    """The GFA plotting package should expose its public analysis plots."""
    from latents.gfa import plotting
    from latents.gfa.plotting import (
        plot_dimensionality_by_type,
        plot_pair_dimensionality,
        plot_pair_shared_variance_fraction,
        plot_pairwise_dimensionality,
        plot_pairwise_shared_variance_fraction,
        plot_shared_variance_fraction_by_type,
    )

    expected_exports = {
        "plot_dimensionality_by_type": plot_dimensionality_by_type,
        "plot_pair_dimensionality": plot_pair_dimensionality,
        "plot_pair_shared_variance_fraction": plot_pair_shared_variance_fraction,
        "plot_pairwise_dimensionality": plot_pairwise_dimensionality,
        "plot_pairwise_shared_variance_fraction": (
            plot_pairwise_shared_variance_fraction
        ),
        "plot_shared_variance_fraction_by_type": (
            plot_shared_variance_fraction_by_type
        ),
    }
    assert plotting.__all__ == list(expected_exports)
    for name, public_object in expected_exports.items():
        assert getattr(plotting, name) is public_object
