"""Visualizations for the group factor analysis dimensionality study."""

from itertools import cycle

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator


def plot_dimensionality_recovery(summary: pd.DataFrame) -> tuple[Figure, Axes]:
    """Plot mean selected dimensionality across sample counts and noise levels.

    Parameters
    ----------
    summary : pandas.DataFrame
        Condition-level table from
        :func:`~benchmarks.gfa.dimensionality.summary.summarize_dimensionality_results`.

    Returns
    -------
    Figure
        Figure with one curve per generating signal-to-noise ratio (SNR).
    Axes
        Axes with a logarithmic sample-count scale and a horizontal reference
        at the generating dimensionality.

    Raises
    ------
    ValueError
        If the summary is empty or mixes generating dimensionalities.

    Notes
    -----
    Shading shows one standard error of the mean on either side of each curve.
    """
    generating_dims = summary["generating_latent_dim"].unique()
    if len(generating_dims) != 1:
        msg = "summary must contain one generating latent dimensionality."
        raise ValueError(msg)
    generating_dim = generating_dims[0]
    figure, axis = plt.subplots(figsize=(7.2, 3.8), layout="constrained")
    markers = cycle(("o", "s", "^", "D", "v"))
    for snr, condition_summary in summary.groupby("signal_to_noise_ratio", sort=True):
        condition_summary = condition_summary.sort_values("n_samples")
        # The summary stores signed error. Add the generating count to recover
        # the mean selected count. This constant shift leaves the error band unchanged.
        _plot_mean_with_standard_error(
            axis,
            condition_summary["n_samples"].to_numpy(),
            generating_dim + condition_summary["dimensionality_error_mean"].to_numpy(),
            condition_summary["dimensionality_error_standard_error"].to_numpy(),
            label=f"SNR {snr:g}",
            marker=next(markers),
        )
    axis.axhline(
        generating_dim,
        color="0.45",
        linestyle="--",
        linewidth=1,
        label=f"Generating count ({generating_dim:g})",
        zorder=1,
    )
    axis.legend(
        loc="upper left",
        bbox_to_anchor=(1.02, 1),
        frameon=False,
    )
    axis.set_ylabel("Selected latent dimensions")
    axis.set_ylim(-0.5, summary["fitted_latent_dim"].max() + 0.5)
    axis.yaxis.set_major_locator(MaxNLocator(nbins=5, integer=True))
    _format_sample_axis(axis)
    sample_counts = np.sort(summary["n_samples"].unique())
    axis.set_xticks(sample_counts, [f"{count:,}" for count in sample_counts])
    axis.set_xlabel("Number of samples")
    return figure, axis


def plot_loading_subspace_recovery(
    summary: pd.DataFrame,
) -> tuple[Figure, tuple[Axes, ...]]:
    """Plot symmetric loading-subspace error across sample counts and noise levels.

    Parameters
    ----------
    summary : pandas.DataFrame
        Condition-level table from
        :func:`~benchmarks.gfa.dimensionality.summary.summarize_dimensionality_results`.

    Returns
    -------
    Figure
        Figure comparing symmetric errors across generating signal-to-noise
        ratios (SNRs).
    tuple of Axes
        One panel per SNR in ascending order, with shared logarithmic
        sample-count and linear error scales.

    Raises
    ------
    ValueError
        If the summary is empty.

    Notes
    -----
    Each curve shows the mean error. Shading extends one standard error of the
    mean on either side.
    """
    return _plot_subspace_metric_panels(
        summary,
        curves=(("loading_subspace_symmetric_error", "Symmetric error", "o"),),
        ylabel="Symmetric subspace error",
    )


def plot_loading_energy_fractions(
    summary: pd.DataFrame,
) -> tuple[Figure, tuple[Axes, ...]]:
    """Compare directional fractions of loading energy outside each subspace.

    Parameters
    ----------
    summary : pandas.DataFrame
        Condition-level table from
        :func:`~benchmarks.gfa.dimensionality.summary.summarize_dimensionality_results`.

    Returns
    -------
    Figure
        Figure showing the fraction of generating loading energy outside the
        fitted span and the fraction of fitted energy outside the generating span.
    tuple of Axes
        One panel per generating signal-to-noise ratio (SNR) in ascending order.

    Raises
    ------
    ValueError
        If the summary is empty.

    Notes
    -----
    Shading shows one standard error of the mean on either side of each curve.
    The fitted-energy curve has gaps where no repetition contributes fitted energy.
    """
    return _plot_subspace_metric_panels(
        summary,
        curves=(
            (
                "generating_energy_outside_fitted_fraction",
                "Generating outside fitted",
                "o",
            ),
            (
                "fitted_energy_outside_generating_fraction",
                "Fitted outside generating",
                "s",
            ),
        ),
        ylabel="Fraction of loading energy",
    )


def _plot_subspace_metric_panels(
    summary: pd.DataFrame,
    *,
    curves: tuple[tuple[str, str, str], ...],
    ylabel: str,
) -> tuple[Figure, tuple[Axes, ...]]:
    """Draw means and uncertainty on matching axes across noise levels."""
    if summary.empty:
        msg = "summary must be nonempty."
        raise ValueError(msg)

    groups = summary.groupby("signal_to_noise_ratio", sort=True)
    n_panels = len(groups)
    figure, axes_grid = plt.subplots(
        1,
        n_panels,
        figsize=(max(4.2, 2.52 * n_panels), 3.35),
        sharex=True,
        sharey=True,
        squeeze=False,
        layout="constrained",
    )
    axes = tuple(axes_grid[0])
    for axis, (snr, condition_summary) in zip(axes, groups, strict=True):
        condition_summary = condition_summary.sort_values("n_samples")
        sample_counts = condition_summary["n_samples"].to_numpy()
        for index, (metric, label, marker) in enumerate(curves):
            line = _plot_mean_with_standard_error(
                axis,
                sample_counts,
                condition_summary[f"{metric}_mean"].to_numpy(),
                condition_summary[f"{metric}_standard_error"].to_numpy(),
                label=label,
                marker=marker,
            )
            if index == 1:
                # Keep both curves visible where the fractions approach zero.
                line.set(linestyle="--", markerfacecolor="none")
        _format_sample_axis(axis)
        axis.set_title(f"SNR {snr:g}", fontsize=11)
        axis.tick_params(labelsize=10)

    # Leave space for markers at both ends of the zero-to-one scale.
    axes[0].set_ylim(-0.04, 1.06)
    axes[0].set_yticks([0, 0.25, 0.5, 0.75, 1], ["0", "0.25", "0.5", "0.75", "1"])
    figure.supxlabel("Number of samples", fontsize=11)
    figure.supylabel(ylabel, fontsize=11)
    if len(curves) > 1:
        handles, labels = axes[0].get_legend_handles_labels()
        figure.legend(
            handles,
            labels,
            loc="outside upper center",
            ncols=len(curves),
            frameon=False,
            fontsize=10,
        )
    return figure, axes


def _plot_mean_with_standard_error(
    axis: Axes,
    sample_counts: np.ndarray,
    mean: np.ndarray,
    standard_error: np.ndarray,
    *,
    label: str,
    marker: str,
) -> Line2D:
    """Plot a mean curve and its matching uncertainty band, and return the line."""
    (line,) = axis.plot(
        sample_counts,
        mean,
        marker=marker,
        label=label,
        markersize=5,
        linewidth=1.5,
        zorder=3,
    )
    axis.fill_between(
        sample_counts,
        mean - standard_error,
        mean + standard_error,
        color=line.get_color(),
        alpha=0.18,
        linewidth=0,
        zorder=2,
    )
    return line


def _format_sample_axis(axis: Axes) -> None:
    """Apply logarithmic sample scaling and the benchmark plot style."""
    axis.set_xscale("log")
    axis.tick_params(axis="x", which="minor", bottom=False)
    axis.spines[["top", "right"]].set_visible(False)
    axis.grid(False, which="both")
