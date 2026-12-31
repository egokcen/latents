"""Hinton diagram visualization."""

import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.axes import Axes


def _as_numpy(matrix: np.ndarray | torch.Tensor) -> np.ndarray:
    """Convert a plotting input to a detached CPU NumPy array."""
    if isinstance(matrix, torch.Tensor):
        return matrix.detach().cpu().numpy()
    return matrix


def hinton_diagram(
    matrix: np.ndarray | torch.Tensor,
    max_weight: float | None = None,
    ax: Axes | None = None,
) -> Axes:
    """Draw a Hinton diagram of a matrix.

    The color of each square reflects the sign of the corresponding matrix
    element, and the size of each square reflects the magnitude of the
    corresponding element.

    Adapted from `Matplotlib's Hinton diagram example
    <https://matplotlib.org/stable/gallery/specialty_plots/hinton_demo.html>`_.

    Parameters
    ----------
    matrix : ndarray or Tensor of shape (M, N) or (M,)
        Matrix or vector to visualize. Tensor inputs are detached and moved to
        the CPU before plotting.
    max_weight : float or None, default None
        Maximum absolute value used to scale square areas. `None` uses the next
        power of two at least as large as the maximum absolute matrix value.
    ax : Axes or None, default None
        Axes on which to draw. `None` uses the current axes.

    Returns
    -------
    Axes
        Axes containing the diagram.

    Examples
    --------
    >>> import torch
    >>> from latents.plotting import hinton_diagram
    >>> loading = torch.randn(10, 5)
    >>> ax = hinton_diagram(loading)
    """
    matrix_array = _as_numpy(matrix)
    ax = ax if ax is not None else plt.gca()

    if max_weight is None:
        maximum = np.abs(matrix_array).max()
        # A unit scale keeps zero matrices well-defined while drawing zero-area
        # squares for every entry.
        max_weight = 1.0 if maximum == 0 else 2 ** np.ceil(np.log2(maximum))

    ax.patch.set_facecolor("white")
    ax.set_aspect("equal", "box")
    ax.xaxis.set_major_locator(plt.NullLocator())
    ax.yaxis.set_major_locator(plt.NullLocator())

    if matrix_array.ndim == 1:
        matrix_array = matrix_array[:, np.newaxis]
    for (y, x), w in np.ndenumerate(matrix_array):
        rect_color = "red" if w > 0 else "blue"
        # Leave white space between adjacent squares even at the maximum weight.
        rect_size = 0.9 * np.sqrt(np.abs(w) / max_weight)
        rect = plt.Rectangle(
            (x - rect_size / 2, y - rect_size / 2),
            rect_size,
            rect_size,
            facecolor=rect_color,
            edgecolor=None,
        )
        ax.add_patch(rect)

    ax.autoscale_view()
    ax.invert_yaxis()
    return ax
