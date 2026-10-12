"""Loading visualization."""

import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.axes import Axes

from latents.data import GroupLayout
from latents.plotting.hinton import hinton_diagram


def _group_names(group_layout: GroupLayout) -> tuple[str, ...]:
    """Return stored group names or stable one-based labels."""
    if group_layout.names is not None:
        return group_layout.names
    return tuple(str(index + 1) for index in range(group_layout.n_groups))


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

    group_centers = [
        group_slice.start + (group_dim - 1) / 2
        for group_slice, group_dim in zip(
            group_layout.slices,
            group_layout.dims,
            strict=True,
        )
    ]
    ax.set_yticks(group_centers, _group_names(group_layout))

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


def plot_loading_mask(
    loading_mask: np.ndarray | torch.Tensor,
    group_layout: GroupLayout,
    *,
    ax: Axes | None = None,
) -> Axes:
    """Plot the groupwise structure of a loading matrix.

    Black cells indicate that a latent variable can contribute to an
    observation group. White cells indicate an exact structural zero.

    Parameters
    ----------
    loading_mask : ndarray or Tensor of shape (n_groups, latent_dim)
        Boolean mask describing the active group--latent relationships. Tensor
        inputs are detached and moved to the CPU for plotting.
    group_layout : GroupLayout
        Observation-group organization associated with the mask rows.
    ax : Axes or None, default None
        Axes on which to draw. `None` uses the current axes.

    Returns
    -------
    Axes
        Axes containing the loading-mask plot.

    Raises
    ------
    TypeError
        If `loading_mask` is not a Boolean array or tensor, or `group_layout`
        is not a `GroupLayout`.
    ValueError
        If `loading_mask` is not a matrix or does not contain one row per
        observation group.

    Examples
    --------
    >>> import torch
    >>> from latents.data import GroupLayout
    >>> from latents.plotting import plot_loading_mask
    >>> loading_mask = torch.tensor([[True, False], [True, True]])
    >>> ax = plot_loading_mask(loading_mask, GroupLayout((3, 4)))
    """
    if not isinstance(loading_mask, (np.ndarray, torch.Tensor)):
        msg = "loading_mask must be a NumPy array or PyTorch tensor."
        raise TypeError(msg)
    if not isinstance(group_layout, GroupLayout):
        msg = "group_layout must be a GroupLayout."
        raise TypeError(msg)
    if loading_mask.ndim != 2:
        msg = "loading_mask must have shape (n_groups, latent_dim)."
        raise ValueError(msg)
    if loading_mask.shape[0] != group_layout.n_groups:
        msg = (
            f"loading_mask must contain {group_layout.n_groups} group rows, "
            f"got {loading_mask.shape[0]}."
        )
        raise ValueError(msg)
    if loading_mask.dtype not in (np.dtype(bool), torch.bool):
        msg = "loading_mask must have Boolean dtype."
        raise TypeError(msg)

    if isinstance(loading_mask, torch.Tensor):
        mask_array = loading_mask.detach().cpu().numpy()
    else:
        mask_array = loading_mask

    ax = ax if ax is not None else plt.gca()
    ax.imshow(
        mask_array,
        cmap="Greys",
        vmin=0,
        vmax=1,
        aspect="auto",
        interpolation="none",
    )
    latent_dim = loading_mask.shape[1]
    ax.set_xticks(np.arange(latent_dim), np.arange(1, latent_dim + 1))
    ax.set_yticks(np.arange(group_layout.n_groups), _group_names(group_layout))
    ax.set_xlabel("Latent variable")
    ax.set_ylabel("Observation group")
    return ax
