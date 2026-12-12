"""Tests for dimensionality-study visualizations."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from benchmarks.gfa.dimensionality.plotting import (
    plot_dimensionality_recovery,
    plot_loading_energy_fractions,
    plot_loading_subspace_recovery,
)


def _dimensionality_summary() -> pd.DataFrame:
    """Construct a two-ratio summary with deliberately unordered sample counts."""
    return pd.DataFrame(
        {
            "n_samples": [1_000, 100, 1_000, 100],
            "signal_to_noise_ratio": [0.1, 0.1, 10.0, 10.0],
            "generating_latent_dim": [3] * 4,
            "fitted_latent_dim": [5] * 4,
            "dimensionality_error_mean": [-2.0, -3.0, 1.0, 0.0],
            "dimensionality_error_standard_error": [0.1, 0.0, 0.1, 0.0],
            "generating_energy_outside_fitted_fraction_mean": [0.6, 1.0, 0.01, 0.1],
            "generating_energy_outside_fitted_fraction_standard_error": [0.01] * 4,
            "fitted_energy_outside_generating_fraction_mean": [0.2, np.nan, 0.02, 0.08],
            "fitted_energy_outside_generating_fraction_standard_error": [
                0.01,
                np.nan,
                0.01,
                0.01,
            ],
            "loading_subspace_symmetric_error_mean": [0.85, 1.0, 0.4, 0.12],
            "loading_subspace_symmetric_error_standard_error": [0.01] * 4,
        }
    )


def test_plots_selected_counts_and_generating_dimension() -> None:
    """Each noise level shows selected counts in order with a generating reference."""
    figure, axis = plot_dimensionality_recovery(_dimensionality_summary())
    low_snr, high_snr, reference = axis.lines

    assert axis.get_xscale() == "log"
    np.testing.assert_array_equal(reference.get_ydata(), [3, 3])
    np.testing.assert_array_equal(low_snr.get_xdata(), [100, 1_000])
    np.testing.assert_array_equal(low_snr.get_ydata(), [0, 1])
    np.testing.assert_array_equal(high_snr.get_ydata(), [3, 4])
    plt.close(figure)


def test_plots_symmetric_error_for_each_ratio() -> None:
    """Each panel uses its own noise level and shares the comparison scales."""
    figure, (low_snr, high_snr) = plot_loading_subspace_recovery(
        _dimensionality_summary()
    )
    (low_symmetric,) = low_snr.lines
    (high_symmetric,) = high_snr.lines

    assert low_snr.get_xscale() == "log"
    assert low_snr.get_shared_x_axes().joined(low_snr, high_snr)
    assert low_snr.get_shared_y_axes().joined(low_snr, high_snr)
    np.testing.assert_array_equal(high_symmetric.get_xdata(), [100, 1_000])
    np.testing.assert_allclose(low_symmetric.get_ydata(), [1.0, 0.85])
    np.testing.assert_allclose(high_symmetric.get_ydata(), [0.12, 0.4])
    plt.close(figure)


def test_plots_both_energy_fractions_with_missing_fitted_energy() -> None:
    """An undefined fraction leaves a gap in just the fitted-energy curve."""
    figure, (low_snr, high_snr) = plot_loading_energy_fractions(
        _dimensionality_summary()
    )
    low_generating, low_fitted = low_snr.lines
    high_generating, high_fitted = high_snr.lines

    np.testing.assert_allclose(low_generating.get_ydata(), [1.0, 0.6])
    np.testing.assert_allclose(low_fitted.get_ydata(), [np.nan, 0.2])
    np.testing.assert_allclose(high_generating.get_ydata(), [0.1, 0.01])
    np.testing.assert_allclose(high_fitted.get_ydata(), [0.08, 0.02])
    plt.close(figure)
