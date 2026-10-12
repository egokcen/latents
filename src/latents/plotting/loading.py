"""Loading-matrix visualization."""

import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.axes import Axes

from latents.data import GroupLayout
from latents.plotting.hinton import hinton_diagram


def plot_loading_matrix(
    loading: np.ndarray | torch.Tensor,
    group_layout: GroupLayout,
    *,
    max_weight: float | None = None,
    ax: Axes | None = None,
) -> Axes:
    """Plot a loading matrix with its observation-group structure.

    Loading signs are represented by color and magnitudes by square area.
    Observation dimensions occupy rows, and latent variables occupy columns.

    Parameters
    ----------
    loading : ndarray or Tensor of shape (observation_dim, latent_dim)
        Loading matrix to visualize. Tensor inputs are detached and moved to
        the CPU by the underlying Hinton diagram.
    group_layout : GroupLayout
        Contiguous organization of the loading matrix's observation rows.
    max_weight : float or None, default None
        Maximum absolute loading used to scale square areas. Supply the same
        value to multiple plots for direct visual comparison. `None` selects a
        scale from `loading`.
    ax : Axes or None, default None
        Axes on which to draw. `None` uses the current axes.

    Returns
    -------
    Axes
        Axes containing the loading-matrix plot.

    Raises
    ------
    TypeError
        If `loading` is not an array or tensor, or `group_layout` is not a
        `GroupLayout`.
    ValueError
        If `loading` is not a matrix or its observation dimension does not
        match `group_layout`.

    Examples
    --------
    >>> import torch
    >>> from latents.data import GroupLayout
    >>> from latents.plotting import plot_loading_matrix
    >>> loading = torch.randn(5, 3)
    >>> ax = plot_loading_matrix(loading, GroupLayout((2, 3)))
    """
    if not isinstance(loading, (np.ndarray, torch.Tensor)):
        msg = "loading must be a NumPy array or PyTorch tensor."
        raise TypeError(msg)
    if not isinstance(group_layout, GroupLayout):
        msg = "group_layout must be a GroupLayout."
        raise TypeError(msg)
    if loading.ndim != 2:
        msg = "loading must have shape (observation_dim, latent_dim)."
        raise ValueError(msg)
    if loading.shape[0] != group_layout.dim:
        msg = (
            f"loading observation dimension must be {group_layout.dim}, "
            f"got {loading.shape[0]}."
        )
        raise ValueError(msg)

    ax = ax if ax is not None else plt.gca()
    hinton_diagram(loading, max_weight=max_weight, ax=ax)

    latent_dim = loading.shape[1]
    ax.set_xticks(np.arange(latent_dim), np.arange(1, latent_dim + 1))

    group_names = group_layout.names
    if group_names is None:
        group_names = tuple(str(index + 1) for index in range(group_layout.n_groups))
    group_centers = [
        group_slice.start + (group_dim - 1) / 2
        for group_slice, group_dim in zip(
            group_layout.slices,
            group_layout.dims,
            strict=True,
        )
    ]
    ax.set_yticks(group_centers, group_names)

    # Half-step positions place dividers between adjacent observation rows.
    for boundary in group_layout.boundaries:
        ax.axhline(boundary - 0.5, color="0.75", linewidth=0.8)

    # Fixed limits preserve rows and columns whose zero-area Hinton squares do
    # not contribute to Matplotlib's automatic extent calculation.
    ax.set_xlim(-0.5, latent_dim - 0.5)
    ax.set_ylim(group_layout.dim - 0.5, -0.5)
    ax.set_xlabel("Latent variable")
    ax.set_ylabel("Observation group")
    return ax
