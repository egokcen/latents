"""Visualization utilities for Group Factor Analysis (GFA) results."""

from collections.abc import Sequence

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.ticker import MaxNLocator

from latents.data import GroupLayout
from latents.gfa.analysis import DimensionalityResult, PairwiseDimensionalityResult


def _resolve_group_names(
    group_layout: GroupLayout,
    group_names: Sequence[str] | None,
) -> list[str]:
    """Resolve plot-specific, layout-provided, or numeric group labels."""
    if group_names is None:
        if group_layout.names is not None:
            return list(group_layout.names)
        return [str(index + 1) for index in range(group_layout.n_groups)]

    labels = list(group_names)
    if len(labels) != group_layout.n_groups:
        msg = "group_names must contain one label per observation group."
        raise ValueError(msg)
    if not all(isinstance(label, str) for label in labels):
        msg = "Each group name must be a string."
        raise TypeError(msg)
    return labels


def _resolve_pair(
    pair: tuple[int, int],
    n_groups: int,
) -> tuple[int, int, int]:
    """Validate a group pair and locate it in lexicographic pair order."""
    if not isinstance(pair, tuple):
        msg = "pair must be a tuple of two group indices."
        raise TypeError(msg)
    if len(pair) != 2:
        msg = "pair must contain exactly two group indices."
        raise ValueError(msg)
    if any(type(index) is not int for index in pair):
        msg = "pair must contain only integer group indices."
        raise TypeError(msg)

    first_group, second_group = pair
    if first_group == second_group:
        msg = "pair must select two distinct groups."
        raise ValueError(msg)
    if any(index < 0 or index >= n_groups for index in pair):
        msg = f"pair indices must be in the interval [0, {n_groups})."
        raise ValueError(msg)

    lower_group, upper_group = sorted(pair)
    # PairwiseDimensionalityResult stores combinations in lexicographic order.
    pair_index = (
        lower_group * (2 * n_groups - lower_group - 1) // 2
        + upper_group
        - lower_group
        - 1
    )
    return first_group, second_group, pair_index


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


def plot_pairwise_dimensionality(
    result: PairwiseDimensionalityResult,
    *,
    group_names: Sequence[str] | None = None,
    ax: Axes | None = None,
) -> Axes:
    """Plot dimensionality shared by every pair of observation groups.

    The diagonal reports the total significant dimensionality of each group.
    Each off-diagonal entry reports the number of latent variables significant
    in both corresponding groups.

    Parameters
    ----------
    result : PairwiseDimensionalityResult
        Pairwise dimensionality analysis to visualize.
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
        If `result` is not a `PairwiseDimensionalityResult`, or if a group name
        is not a string.
    ValueError
        If the number of group names does not match the analysis.

    Examples
    --------
    >>> from latents.gfa.analysis import analyze_pairwise_dimensionality
    >>> pairwise = analyze_pairwise_dimensionality(dimensionality)
    >>> ax = plot_pairwise_dimensionality(pairwise)
    """
    if not isinstance(result, PairwiseDimensionalityResult):
        msg = "result must be a PairwiseDimensionalityResult."
        raise TypeError(msg)

    n_groups = result.group_layout.n_groups
    labels = _resolve_group_names(result.group_layout, group_names)

    # Keep device transfer and NumPy conversion at the plotting boundary so
    # callers can retain the original tensor-valued analysis result.
    pairs = result.pairs.detach().cpu().numpy()
    group_dimensionality = result.group_dimensionality.detach().cpu().numpy()
    shared_dimensionality = result.shared_dimensionality.detach().cpu().numpy()

    matrix = np.zeros((n_groups, n_groups), dtype=np.int64)
    np.fill_diagonal(matrix, group_dimensionality)
    matrix[pairs[:, 0], pairs[:, 1]] = shared_dimensionality
    matrix[pairs[:, 1], pairs[:, 0]] = shared_dimensionality

    ax = ax if ax is not None else plt.gca()
    ax.imshow(matrix, cmap="Blues", vmin=0, interpolation="none")

    # Dark cells receive light labels so every integer remains legible.
    contrast_threshold = matrix.max() / 2
    for row, column in np.ndindex(matrix.shape):
        color = "white" if matrix[row, column] > contrast_threshold else "black"
        ax.text(
            column,
            row,
            str(matrix[row, column]),
            ha="center",
            va="center",
            color=color,
        )

    positions = np.arange(n_groups)
    ax.set_xticks(positions, labels=labels)
    ax.set_yticks(positions, labels=labels)
    ax.set_xlabel("Group")
    ax.set_ylabel("Group")
    ax.set_aspect("equal", "box")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    return ax


def plot_pair_dimensionality(
    result: PairwiseDimensionalityResult,
    pair: tuple[int, int],
    *,
    group_names: Sequence[str] | None = None,
    ax: Axes | None = None,
) -> Axes:
    """Compare total and shared dimensionality for one group pair.

    Parameters
    ----------
    result : PairwiseDimensionalityResult
        Pairwise dimensionality analysis to visualize.
    pair : tuple of int
        Two distinct group indices. Their order determines the order of the
        group-total bars.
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
        If `result`, `pair`, or a group name has an incompatible type.
    ValueError
        If the pair or number of group names is invalid.

    Examples
    --------
    >>> from latents.gfa.analysis import analyze_pairwise_dimensionality
    >>> pairwise = analyze_pairwise_dimensionality(dimensionality)
    >>> ax = plot_pair_dimensionality(pairwise, pair=(0, 1))
    """
    if not isinstance(result, PairwiseDimensionalityResult):
        msg = "result must be a PairwiseDimensionalityResult."
        raise TypeError(msg)

    n_groups = result.group_layout.n_groups
    labels = _resolve_group_names(result.group_layout, group_names)
    first_group, second_group, pair_index = _resolve_pair(pair, n_groups)

    group_dimensionality = result.group_dimensionality.detach().cpu().numpy()
    shared_dimensionality = result.shared_dimensionality.detach().cpu().numpy()
    values = np.array(
        [
            group_dimensionality[first_group],
            shared_dimensionality[pair_index],
            group_dimensionality[second_group],
        ],
    )
    tick_labels = [
        f"{labels[first_group]} total",
        "Shared",
        f"{labels[second_group]} total",
    ]

    ax = ax if ax is not None else plt.gca()
    bars = ax.bar(tick_labels, values, color=["C0", "C1", "C0"])
    ax.bar_label(bars, padding=3)
    ax.set_ylabel("Dimensionality")
    ax.yaxis.set_major_locator(MaxNLocator(integer=True))
    ax.margins(y=0.15)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    return ax


def plot_pair_shared_variance_fraction(
    result: PairwiseDimensionalityResult,
    pair: tuple[int, int],
    *,
    group_names: Sequence[str] | None = None,
    ax: Axes | None = None,
) -> Axes:
    """Compare pairwise shared-variance fractions between two groups.

    Each bar reports the fraction of one group's shared variance attributed to
    latent variables that are significant in both selected groups. The values
    can differ because they are normalized separately within each group.

    Parameters
    ----------
    result : PairwiseDimensionalityResult
        Pairwise dimensionality analysis to visualize.
    pair : tuple of int
        Two distinct group indices. Their order determines the order of the
        bars.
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
        If `result`, `pair`, or a group name has an incompatible type.
    ValueError
        If the pair or number of group names is invalid.

    Examples
    --------
    >>> from latents.gfa.analysis import analyze_pairwise_dimensionality
    >>> pairwise = analyze_pairwise_dimensionality(dimensionality)
    >>> ax = plot_pair_shared_variance_fraction(pairwise, pair=(0, 1))
    """
    if not isinstance(result, PairwiseDimensionalityResult):
        msg = "result must be a PairwiseDimensionalityResult."
        raise TypeError(msg)

    n_groups = result.group_layout.n_groups
    labels = _resolve_group_names(result.group_layout, group_names)
    first_group, second_group, pair_index = _resolve_pair(pair, n_groups)

    pair_fraction = result.shared_variance_fraction[pair_index].detach().cpu().numpy()
    # Fractions follow the ascending group order stored by the pairwise result.
    # Reverse them when the requested display order is descending.
    values = pair_fraction if first_group < second_group else pair_fraction[::-1]

    ax = ax if ax is not None else plt.gca()
    bars = ax.bar(
        [labels[first_group], labels[second_group]],
        values,
        color="C0",
    )
    ax.bar_label(bars, labels=[f"{value:.2f}" for value in values], padding=3)
    ax.set_ylabel("Fraction of shared variance")
    ax.set_ylim(0, 1)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    return ax


def plot_pairwise_shared_variance_fraction(
    result: PairwiseDimensionalityResult,
    *,
    group_names: Sequence[str] | None = None,
    ax: Axes | None = None,
) -> Axes:
    """Plot the shared-variance fraction associated with every group pair.

    Cell ``(i, j)`` reports the fraction of group ``i``'s shared variance
    attributed to latent variables that are significant in both group ``i``
    and group ``j``. The matrix is generally asymmetric because shared-variance
    fractions are normalized separately within each group.

    Parameters
    ----------
    result : PairwiseDimensionalityResult
        Pairwise dimensionality analysis to visualize.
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
        If `result` is not a `PairwiseDimensionalityResult`, or if a group name
        is not a string.
    ValueError
        If the number of group names does not match the analysis.

    Examples
    --------
    >>> from latents.gfa.analysis import analyze_pairwise_dimensionality
    >>> pairwise = analyze_pairwise_dimensionality(dimensionality)
    >>> ax = plot_pairwise_shared_variance_fraction(pairwise)
    """
    if not isinstance(result, PairwiseDimensionalityResult):
        msg = "result must be a PairwiseDimensionalityResult."
        raise TypeError(msg)

    n_groups = result.group_layout.n_groups
    labels = _resolve_group_names(result.group_layout, group_names)

    # The two columns hold fractions normalized within the first and second
    # groups of each pair, respectively.
    pairs = result.pairs.detach().cpu().numpy()
    fractions = result.shared_variance_fraction.detach().cpu().numpy()
    matrix = np.full((n_groups, n_groups), np.nan)
    matrix[pairs[:, 0], pairs[:, 1]] = fractions[:, 0]
    matrix[pairs[:, 1], pairs[:, 0]] = fractions[:, 1]

    ax = ax if ax is not None else plt.gca()
    ax.imshow(matrix, cmap="Blues", vmin=0, vmax=1, interpolation="none")

    for row, column in np.ndindex(matrix.shape):
        if row == column:
            continue
        value = matrix[row, column]
        color = "white" if value > 0.5 else "black"
        ax.text(
            column,
            row,
            f"{value:.2f}",
            ha="center",
            va="center",
            color=color,
        )

    positions = np.arange(n_groups)
    ax.set_xticks(positions, labels=labels)
    ax.set_yticks(positions, labels=labels)
    ax.set_xlabel("Partner group")
    ax.set_ylabel("Reference group")
    ax.set_aspect("equal", "box")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    return ax
