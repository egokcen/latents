"""Tests for GFA recovery-study visualizations."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from benchmarks.gfa.recovery.plotting import plot_recovery_sweep


def _recovery_summary(*, sweep: str = "n_samples") -> pd.DataFrame:
    """Construct a compact condition summary for plotting tests."""
    x = np.array([100.0, 1_000.0])
    summary: dict[str, object] = {
        "sweep": [sweep, sweep],
        sweep: x,
    }
    metrics = {
        "loading_subspace_omission_error": np.array([0.4, 0.2]),
        "loading_subspace_symmetric_error": np.array([0.5, 0.3]),
        "offset_relative_error": np.array([0.3, 0.1]),
        "noise_variance_relative_error": np.array([0.2, 0.1]),
        "ard_variance_relative_error": np.array([0.6, 0.5]),
        "denoised_signal_r2": np.array([0.7, 0.8]),
        "denoised_signal_r2_limit": np.array([0.9, 0.9]),
        "prediction_r2": np.array([0.4, 0.5]),
        "prediction_r2_limit": np.array([0.6, 0.6]),
    }
    for metric, mean in metrics.items():
        summary[f"{metric}_mean"] = mean
        summary[f"{metric}_standard_error"] = np.full(2, 0.01)
    return pd.DataFrame(summary)


def test_plots_recovery_metrics_and_sample_limits() -> None:
    """The panels preserve metric meanings and the sample-sweep limits."""
    figure, axes = plot_recovery_sweep(_recovery_summary(), sweep="n_samples")

    np.testing.assert_allclose(axes[0].lines[0].get_ydata(), [0.4, 0.2])
    np.testing.assert_allclose(axes[1].lines[2].get_ydata(), [0.6, 0.5])
    np.testing.assert_allclose(axes[2].lines[0].get_ydata(), [0.3, 0.2])
    np.testing.assert_allclose(axes[2].lines[1].get_ydata(), [0.6, 0.5])
    np.testing.assert_allclose(axes[2].lines[2].get_ydata(), [0.1, 0.1])
    np.testing.assert_allclose(axes[2].lines[3].get_ydata(), [0.4, 0.4])
    plt.close(figure)


def test_renders_missing_single_group_prediction() -> None:
    """A missing single-group prediction value does not prevent rendering."""
    summary = _recovery_summary(sweep="n_groups")
    summary["n_groups"] = [1, 2]
    summary.loc[0, "prediction_r2_mean"] = np.nan
    summary.loc[0, "prediction_r2_standard_error"] = np.nan

    figure, axes = plot_recovery_sweep(summary, sweep="n_groups")
    figure.canvas.draw()

    assert len(axes) == 3
    assert len({axis.get_ylim() for axis in axes}) == 1
    plt.close(figure)
