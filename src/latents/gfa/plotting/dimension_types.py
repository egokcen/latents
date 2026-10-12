"""Plots for exact Group Factor Analysis dimension types."""

from collections.abc import Sequence

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.ticker import MaxNLocator

from latents.gfa.analysis import DimensionalityResult
from latents.gfa.plotting._common import _resolve_group_names


def _resolve_dimension_types(
    result: DimensionalityResult,
    group_names: Sequence[str],
    include_insignificant: bool,
) -> list[tuple[int, str]]:
    """Order dimension-type indices and construct their display labels."""
    dimension_types = result.dimension_types.detach().cpu().numpy()
    entries: list[tuple[tuple[int, tuple[int, ...]], int, str]] = []
    for type_index, membership in enumerate(dimension_types):
        involved_groups = tuple(np.flatnonzero(membership))
        if not involved_groups:
            if include_insignificant:
                # The insignificant type follows every scientifically
                # interpretable group-membership type.
                sort_key = (result.group_layout.n_groups + 1, ())
                entries.append((sort_key, type_index, "Not significant"))
            continue

        sort_key = (len(involved_groups), involved_groups)
        label = "-".join(group_names[index] for index in involved_groups)
        entries.append((sort_key, type_index, label))

    entries.sort(key=lambda entry: entry[0])
    return [(entry[1], entry[2]) for entry in entries]


def plot_dimensionality_by_type(
    result: DimensionalityResult,
    *,
    include_insignificant: bool = False,
    group_names: Sequence[str] | None = None,
    ax: Axes | None = None,
) -> Axes:
    """Plot latent dimensionality for each exact group-membership type.

    Each latent variable belongs to one exclusive type. For example, a latent
    variable significant in Groups A, B, and C contributes only to the A-B-C
    type, rather than to each pairwise type.

    Parameters
    ----------
    result : DimensionalityResult
        Groupwise dimensionality analysis to visualize.
    include_insignificant : bool, default False
        Whether to include latent variables that are not significant in any
        group.
    group_names : sequence of str or None, default None
        Plot-specific labels for the observation groups. These override names
        stored by the result's group layout. `None` uses the stored names when
        available, then falls back to one-based numeric labels.
    ax : Axes or None, default None
        Axes on which to draw. `None` uses the current axes.

    Returns
    -------
    Axes
        Axes containing the bar plot.

    Raises
    ------
    TypeError
        If `result`, `include_insignificant`, or a group name has an
        incompatible type.
    ValueError
        If the number of group names does not match the analysis.

    Examples
    --------
    >>> from latents.gfa.plotting import plot_dimensionality_by_type
    >>> ax = plot_dimensionality_by_type(dimensionality)
    """
    if not isinstance(result, DimensionalityResult):
        msg = "result must be a DimensionalityResult."
        raise TypeError(msg)
    if type(include_insignificant) is not bool:
        msg = "include_insignificant must be a bool."
        raise TypeError(msg)

    labels = _resolve_group_names(result.group_layout, group_names)
    counts = result.counts.detach().cpu().numpy()
    dimension_types = _resolve_dimension_types(
        result,
        labels,
        include_insignificant,
    )
    ax = ax if ax is not None else plt.gca()

    if dimension_types:
        type_indices = [entry[0] for entry in dimension_types]
        tick_labels = [entry[1] for entry in dimension_types]
        values = counts[type_indices]
        bars = ax.bar(tick_labels, values, color="C0")
        ax.bar_label(bars, padding=3)
        plt.setp(
            ax.get_xticklabels(),
            rotation=30,
            ha="right",
            rotation_mode="anchor",
        )
        ax.margins(y=0.15)
    else:
        ax.text(
            0.5,
            0.5,
            "No significant dimensions",
            ha="center",
            va="center",
            transform=ax.transAxes,
        )
        ax.set_xticks([])

    ax.set_ylabel("Dimensionality")
    ax.yaxis.set_major_locator(MaxNLocator(integer=True))
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    return ax


def plot_shared_variance_fraction_by_type(
    result: DimensionalityResult,
    *,
    include_insignificant: bool = False,
    group_names: Sequence[str] | None = None,
    ax: Axes | None = None,
) -> Axes:
    """Plot groupwise shared-variance fractions by dimension type.

    Each column represents one exclusive group-membership type. Rows preserve
    each group's separate shared-variance normalization. A value can be nonzero
    even when that group is absent from the type because statistical
    insignificance does not imply an exactly zero loading.

    Parameters
    ----------
    result : DimensionalityResult
        Groupwise dimensionality analysis to visualize.
    include_insignificant : bool, default False
        Whether to include latent variables that are not significant in any
        group.
    group_names : sequence of str or None, default None
        Plot-specific labels for the observation groups. These override names
        stored by the result's group layout. `None` uses the stored names when
        available, then falls back to one-based numeric labels.
    ax : Axes or None, default None
        Axes on which to draw. `None` uses the current axes.

    Returns
    -------
    Axes
        Axes containing the annotated matrix.

    Raises
    ------
    TypeError
        If `result`, `include_insignificant`, or a group name has an
        incompatible type.
    ValueError
        If the number of group names does not match the analysis.

    Examples
    --------
    >>> from latents.gfa.plotting import plot_shared_variance_fraction_by_type
    >>> ax = plot_shared_variance_fraction_by_type(dimensionality)
    """
    if not isinstance(result, DimensionalityResult):
        msg = "result must be a DimensionalityResult."
        raise TypeError(msg)
    if type(include_insignificant) is not bool:
        msg = "include_insignificant must be a bool."
        raise TypeError(msg)

    labels = _resolve_group_names(result.group_layout, group_names)
    dimension_types = _resolve_dimension_types(
        result,
        labels,
        include_insignificant,
    )
    ax = ax if ax is not None else plt.gca()

    if dimension_types:
        type_indices = [entry[0] for entry in dimension_types]
        type_labels = [entry[1] for entry in dimension_types]
        fractions = (
            result.shared_variance_fraction_by_type[type_indices]
            .detach()
            .cpu()
            .numpy()
            .T
        )
        ax.imshow(
            fractions,
            cmap="Blues",
            vmin=0,
            vmax=1,
            aspect="auto",
            interpolation="none",
        )

        for row, column in np.ndindex(fractions.shape):
            value = fractions[row, column]
            color = "white" if value > 0.5 else "black"
            ax.text(
                column,
                row,
                f"{value:.2f}",
                ha="center",
                va="center",
                color=color,
            )

        ax.set_xticks(np.arange(len(type_labels)), labels=type_labels)
        ax.set_yticks(np.arange(len(labels)), labels=labels)
        plt.setp(
            ax.get_xticklabels(),
            rotation=30,
            ha="right",
            rotation_mode="anchor",
        )
    else:
        ax.text(
            0.5,
            0.5,
            "No significant dimensions",
            ha="center",
            va="center",
            transform=ax.transAxes,
        )
        ax.set_xticks([])
        ax.set_yticks(np.arange(len(labels)), labels=labels)

    ax.set_xlabel("Dimension type")
    ax.set_ylabel("Group")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    return ax
