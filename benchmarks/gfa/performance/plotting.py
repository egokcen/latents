"""Figures for group factor analysis performance studies."""

import matplotlib.pyplot as plt
import pandas as pd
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
