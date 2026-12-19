"""Figures for group factor analysis performance studies."""

import math

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import TwoSlopeNorm
from matplotlib.figure import Figure
from matplotlib.ticker import LogLocator, ScalarFormatter

_SCALING_PANELS = (
    ("n_samples", "Number of samples ($N$)", 1, "Linear ($N$)"),
    ("observation_dim", "Total observed dimensions ($D$)", 1, "Linear ($D$)"),
    ("fitted_latent_dim", "Fitted latent dimensions ($K$)", 3, "Cubic ($K^3$)"),
    ("n_groups", "Number of groups ($M$)", 0, "Constant"),
)


def plot_iteration_scaling(summary: pd.DataFrame) -> Figure:
    """Plot median time per iteration across the four scaling sweeps.

    Parameters
    ----------
    summary : pandas.DataFrame
        One row per workload with the sweep, four workload dimensions, and the
        median, first, and third quartiles of time per iteration in seconds.
        Include one shared workload labeled `"baseline"` in the sweep column.

    Returns
    -------
    Figure
        Four log-log panels with a shared vertical scale in milliseconds.
    """
    figure, axes = plt.subplots(
        2, 2, figsize=(9, 5.6), sharey=True, layout="constrained"
    )
    baseline = summary.loc[summary["sweep"] == "baseline"].iloc[0]
    for axis, (factor, xlabel, power, reference) in zip(
        axes.flat, _SCALING_PANELS, strict=True
    ):
        sweep = summary.loc[summary["sweep"].isin(["baseline", factor])].sort_values(
            factor
        )
        sizes = sweep[factor].to_numpy()
        times = 1_000 * sweep["median_seconds_per_iteration"].to_numpy()
        lower = 1_000 * sweep["q1_seconds_per_iteration"].to_numpy()
        upper = 1_000 * sweep["q3_seconds_per_iteration"].to_numpy()

        # Offset the references so the measured curves stay visible.
        # The increasing guides emphasize the high end of each sweep.
        reference_sizes = sizes[-3:] if power else sizes
        reference_times = 0.7 * times[-1] * (reference_sizes / sizes[-1]) ** power
        axis.plot(reference_sizes, reference_times, "--", color="0.42", label=reference)
        axis.fill_between(sizes, lower, upper, color="C0", alpha=0.2)
        axis.plot(sizes, times, "o-", color="C0", linewidth=1.8, markersize=5)
        axis.plot(
            baseline[factor],
            1_000 * baseline["median_seconds_per_iteration"],
            marker="o",
            markerfacecolor="white",
            markeredgecolor="C0",
            markersize=5,
        )

        axis.set_xscale("log")
        axis.set_yscale("log")
        tick_labels = [
            f"{size / 1_000:g}k" if size >= 1_000 else f"{size:g}" for size in sizes
        ]
        axis.set_xticks(sizes, labels=tick_labels)
        axis.tick_params(axis="x", labelsize=9)
        axis.tick_params(which="minor", bottom=False, left=False)
        axis.set_xlabel(xlabel)
        axis.legend(loc="upper left", frameon=False)
        axis.spines[["top", "right"]].set_visible(False)
        axis.grid(False)

    axes[0, 0].yaxis.set_major_locator(LogLocator(base=10, subs=(1, 2, 5)))
    axes[0, 0].yaxis.set_major_formatter(ScalarFormatter())
    figure.supylabel("Time per iteration (ms)")
    return figure


def plot_device_crossover(summary: pd.DataFrame) -> Figure:
    """Plot relative iteration time across the crossover grid.

    Parameters
    ----------
    summary : pandas.DataFrame
        Execution summary with one median time per setting. Rows marked by
        `in_crossover_grid` must include both devices and modes in double
        precision with eight host threads at each sample and feature count.

    Returns
    -------
    Figure
        Two heatmaps with a shared color scale centered at equal runtime.
        Each ratio divides central processing unit (CPU) time by graphics
        processing unit (GPU) time.
    """
    grid = summary.loc[
        summary["in_crossover_grid"]
        & (summary["dtype"] == "float64")
        & (summary["num_threads"] == 8)
    ]
    times = grid.pivot(
        index=["mode", "n_samples", "observation_dim"],
        columns="device",
        values="median_seconds_per_iteration",
    )
    ratios = times["cpu"] / times["cuda"]
    # A logarithmic scale makes multiplicative changes in runtime easy to compare.
    log_ratios = np.log2(ratios.to_numpy())
    low = min(-1, math.floor(log_ratios.min()))
    high = max(1, math.ceil(log_ratios.max()))
    colors = plt.get_cmap("RdBu")
    norm = TwoSlopeNorm(vmin=low, vcenter=0, vmax=high)

    figure, axes = plt.subplots(
        1, 2, figsize=(8.4, 4), sharey=True, layout="constrained"
    )
    for axis, mode in zip(axes, ("eager", "compiled"), strict=True):
        panel = ratios.loc[mode].unstack("observation_dim")
        values = panel.to_numpy()
        image = axis.imshow(
            np.log2(values),
            cmap=colors,
            norm=norm,
            interpolation="nearest",
            origin="lower",
        )
        for (row, column), ratio in np.ndenumerate(values):
            red, green, blue, _ = colors(norm(np.log2(ratio)))
            brightness = 0.2126 * red + 0.7152 * green + 0.0722 * blue
            axis.text(
                column,
                row,
                f"{ratio:.2g}\N{MULTIPLICATION SIGN}",
                ha="center",
                va="center",
                color="white" if brightness < 0.55 else "black",
            )
        axis.set_xticks(
            range(len(panel.columns)), labels=[f"{n:,}" for n in panel.columns]
        )
        axis.set_yticks(range(len(panel.index)), labels=[f"{n:,}" for n in panel.index])
        axis.set_xlabel("Observed features")
        axis.set_title(mode.capitalize())
        axis.tick_params(length=0)
        axis.spines[:].set_visible(False)
        axis.grid(False)

    axes[0].set_ylabel("Samples")
    ticks = list(range(low, high + 1))
    colorbar = figure.colorbar(image, ax=axes, ticks=ticks, shrink=0.85)
    colorbar.set_ticklabels([f"{2.0**tick:g}\N{MULTIPLICATION SIGN}" for tick in ticks])
    colorbar.set_label("CPU time / GPU time")
    return figure
