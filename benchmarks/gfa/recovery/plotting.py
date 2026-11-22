"""Visualizations for group factor analysis recovery studies."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.figure import Figure

from benchmarks.gfa.design import RECOVERY_SWEEP_NAMES, RecoverySweepName

_SWEEP_LABELS: dict[RecoverySweepName, str] = {
    "n_samples": "Number of samples",
    "observation_dim_per_group": "Observed dimensions per group",
    "generating_latent_dim": "Generating latent dimensions",
    "n_groups": "Number of groups",
    "signal_to_noise_ratio": "Signal-to-noise ratio",
}


def plot_recovery_sweep(
    summary: pd.DataFrame,
    *,
    sweep: RecoverySweepName,
) -> tuple[Figure, tuple[Axes, Axes, Axes]]:
    """Plot subspace, parameter, and signal recovery for one GFA sweep.

    Parameters
    ----------
    summary : pandas.DataFrame
        Condition-level recovery summary produced by
        :func:`~benchmarks.gfa.recovery.summary.summarize_recovery_results`.
    sweep : str
        Recovery factor to plot.

    Returns
    -------
    Figure
        Matplotlib figure containing the complete sweep summary.
    tuple of Axes
        Loading-subspace, observation-parameter, and signal-recovery axes.

    Raises
    ------
    ValueError
        If `sweep` is unsupported or absent from `summary`.

    Notes
    -----
    All panels show means and standard errors across independent repetitions.
    Signal and prediction quality are displayed as unexplained variance,
    ``1 - R²``, so lower values indicate better recovery throughout the figure.
    """
    if sweep not in RECOVERY_SWEEP_NAMES:
        msg = f"sweep must be one of {RECOVERY_SWEEP_NAMES}."
        raise ValueError(msg)
    sweep_summary = summary.loc[summary["sweep"] == sweep].sort_values(sweep)
    if sweep_summary.empty:
        msg = f"summary does not contain the {sweep!r} sweep."
        raise ValueError(msg)

    figure, axes_array = plt.subplots(1, 3, figsize=(12, 3.5))
    axes = tuple(axes_array)
    x = sweep_summary[sweep].to_numpy()

    _plot_summary_metric(
        axes[0],
        x,
        sweep_summary,
        metric="loading_subspace_omission_error",
        label="Omission",
        color="C0",
        marker="o",
    )
    _plot_summary_metric(
        axes[0],
        x,
        sweep_summary,
        metric="loading_subspace_symmetric_error",
        label="Symmetric",
        color="C1",
        marker="s",
    )

    _plot_summary_metric(
        axes[1],
        x,
        sweep_summary,
        metric="offset_relative_error",
        label="Offset",
        color="C2",
        marker="o",
    )
    _plot_summary_metric(
        axes[1],
        x,
        sweep_summary,
        metric="noise_variance_relative_error",
        label="Noise variance",
        color="C3",
        marker="s",
    )
    _plot_summary_metric(
        axes[1],
        x,
        sweep_summary,
        metric="ard_variance_relative_error",
        label="ARD variance",
        color="C4",
        marker="^",
    )

    _plot_summary_metric(
        axes[2],
        x,
        sweep_summary,
        metric="denoised_signal_r2",
        label="Denoised signal",
        color="C5",
        marker="o",
        invert=True,
    )
    _plot_summary_metric(
        axes[2],
        x,
        sweep_summary,
        metric="prediction_r2",
        label="Cross-group prediction",
        color="C6",
        marker="s",
        invert=True,
    )
    if sweep == "n_samples":
        _plot_reference_slope(
            axes[0],
            x,
            anchor=0.65 * sweep_summary["loading_subspace_omission_error_mean"].iloc[0],
            slope=-0.5,
            label="$N^{-1/2}$",
        )
        _plot_reference_slope(
            axes[1],
            x,
            anchor=0.65 * sweep_summary["offset_relative_error_mean"].iloc[0],
            slope=-0.5,
            label="$N^{-1/2}$",
        )
        _plot_recovery_limit(
            axes[2],
            x,
            sweep_summary,
            metric="denoised_signal_r2_limit",
            label="Denoised-signal limit",
            color="C5",
        )
        _plot_recovery_limit(
            axes[2],
            x,
            sweep_summary,
            metric="prediction_r2_limit",
            label="Prediction limit",
            color="C6",
        )
    elif sweep == "observation_dim_per_group":
        _plot_reference_slope(
            axes[1],
            x,
            anchor=0.7 * sweep_summary["ard_variance_relative_error_mean"].iloc[0],
            slope=-0.5,
            label="_nolegend_",
        )
        # A direct label keeps the reference out of the curve legend.
        axes[1].text(
            0.35,
            0.60,
            "$D_m^{-1/2}$",
            color="0.4",
            transform=axes[1].transAxes,
        )
    elif sweep == "n_groups":
        _plot_reference_slope(
            axes[1],
            x,
            anchor=0.75 * sweep_summary["ard_variance_relative_error_mean"].iloc[0],
            slope=0.5,
            label="$M^{1/2}$",
        )
    elif sweep == "signal_to_noise_ratio":
        high_snr = x >= 0.3
        _plot_reference_slope(
            axes[0],
            x[high_snr],
            anchor=0.7
            * sweep_summary.loc[
                high_snr,
                "loading_subspace_omission_error_mean",
            ].iloc[0],
            slope=-0.5,
            label=r"$\mathrm{SNR}^{-1/2}$",
        )

    panel_settings = (
        ("Loading subspaces", "Subspace error"),
        ("Observation parameters", "Relative error"),
        ("Signals and prediction", "Unexplained variance ($1 - R^2$)"),
    )
    for axis, (title, ylabel) in zip(axes, panel_settings, strict=True):
        axis.set_xscale("log")
        axis.set_yscale("log")
        axis.set_xlabel(_SWEEP_LABELS[sweep])
        axis.set_ylabel(ylabel)
        axis.set_title(title)
        axis.legend(frameon=False)
        axis.spines["top"].set_visible(False)
        axis.spines["right"].set_visible(False)
        axis.grid(False)

    # A shared error range prevents small absolute changes in one panel from
    # appearing larger merely because Matplotlib selected tighter limits there.
    y_limits = tuple(axis.get_ylim() for axis in axes)
    common_limits = (
        min(limits[0] for limits in y_limits),
        max(limits[1] for limits in y_limits),
    )
    for axis in axes:
        axis.set_ylim(common_limits)

    figure.tight_layout()
    return figure, axes


def _plot_summary_metric(
    axis: Axes,
    x: np.ndarray,
    summary: pd.DataFrame,
    *,
    metric: str,
    label: str,
    color: str,
    marker: str,
    invert: bool = False,
) -> None:
    """Plot one recovery mean and its standard-error band."""
    mean = summary[f"{metric}_mean"].to_numpy()
    standard_error = summary[f"{metric}_standard_error"].to_numpy()
    if invert:
        mean = 1.0 - mean

    axis.plot(
        x,
        mean,
        color=color,
        label=label,
        marker=marker,
        linewidth=1.5,
        markersize=5,
        zorder=3,
    )
    axis.fill_between(
        x,
        mean - standard_error,
        mean + standard_error,
        color=color,
        alpha=0.18,
        linewidth=0,
        zorder=2,
    )


def _plot_recovery_limit(
    axis: Axes,
    x: np.ndarray,
    summary: pd.DataFrame,
    *,
    metric: str,
    label: str,
    color: str,
) -> None:
    """Plot one analytic limit in the same error convention as its metric."""
    error_limit = 1.0 - summary[f"{metric}_mean"].to_numpy()
    axis.plot(
        x,
        error_limit,
        color=color,
        label=label,
        linestyle="--",
        linewidth=1.25,
        zorder=1,
    )


def _plot_reference_slope(
    axis: Axes,
    x: np.ndarray,
    *,
    anchor: float,
    slope: float,
    label: str,
) -> None:
    """Plot a log-log reference slope across the sweep range."""
    reference_x = np.array([x[0], x[-1]])
    reference_y = anchor * (reference_x / reference_x[0]) ** slope
    axis.plot(
        reference_x,
        reference_y,
        color="0.4",
        label=label,
        linestyle="--",
        linewidth=1.25,
        zorder=1,
    )
