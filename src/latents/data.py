"""Data layouts and observation containers for latent variable models."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import accumulate

import numpy as np
import torch


@dataclass(frozen=True, slots=True)
class GroupLayout:
    """Describe contiguous groups along a tensor's final dimension.

    Parameters
    ----------
    dims : tuple of int
        Dimensionality of each group. Every value must be positive.
    names : tuple of str or None, default None
        Optional group names in the same order as `dims`.

    Examples
    --------
    Split a feature-last tensor into groups:

    >>> import torch
    >>> from latents.data import GroupLayout
    >>> layout = GroupLayout((2, 3))
    >>> groups = layout.split(torch.zeros(10, 5))
    >>> [group.shape for group in groups]
    [torch.Size([10, 2]), torch.Size([10, 3])]
    """

    dims: tuple[int, ...]
    names: tuple[str, ...] | None = None

    def __post_init__(self) -> None:
        if not self.dims:
            msg = "dims must contain at least one group."
            raise ValueError(msg)
        if any(type(dim) is not int for dim in self.dims):
            msg = "dims must contain only integers."
            raise TypeError(msg)
        if any(dim <= 0 for dim in self.dims):
            msg = "dims must contain only positive values."
            raise ValueError(msg)

        if self.names is not None:
            if len(self.names) != len(self.dims):
                msg = "names and dims must contain the same number of groups."
                raise ValueError(msg)
            if any(not isinstance(name, str) for name in self.names):
                msg = "names must contain only strings."
                raise TypeError(msg)

    @property
    def dim(self) -> int:
        """Total dimensionality across all groups."""
        return sum(self.dims)

    @property
    def n_groups(self) -> int:
        """Number of groups."""
        return len(self.dims)

    @property
    def boundaries(self) -> tuple[int, ...]:
        """Exclusive boundaries between contiguous groups."""
        return tuple(accumulate(self.dims))[:-1]

    @property
    def slices(self) -> tuple[slice, ...]:
        """Slices selecting each group from a feature-last tensor."""
        starts = (0, *self.boundaries)
        stops = (*self.boundaries, self.dim)
        return tuple(
            slice(start, stop) for start, stop in zip(starts, stops, strict=True)
        )

    def split(self, tensor: torch.Tensor) -> tuple[torch.Tensor, ...]:
        """Split a tensor into group views along its final dimension.

        Parameters
        ----------
        tensor : Tensor, shape (..., dim)
            Feature-last tensor whose final dimension matches `dim`.

        Returns
        -------
        tuple of Tensor
            One view per group, preserving all leading dimensions.

        Raises
        ------
        ValueError
            If `tensor` is scalar or its final dimension does not match `dim`.
        """
        if tensor.ndim == 0 or tensor.shape[-1] != self.dim:
            shape = tuple(tensor.shape)
            msg = f"tensor must have final dimension {self.dim}, got {shape}."
            raise ValueError(msg)
        return torch.split(tensor, self.dims, dim=-1)


class ObsStatic:
    """Store and manipulate views of observed static data.

    Parameters
    ----------
    data : ndarray of float, shape (y_dim, n_samples)
        Observed data. Groups are stacked vertically. For example, if there
        are three groups with dimensionalities 2, 3, and 4, then ``data`` is a
        ndarray of shape ``(9, n_samples)``, and ``data[:2, :]`` contains the first
        group, ``data[2:5, :]`` contains the second group, and ``data[5:, :]``
        contains the third group.
    dims : ndarray of int, shape (n_groups,)
        Dimensionalities of each observed group.

    Attributes
    ----------
    data : ndarray of float, shape (y_dim, n_samples)
        Observed data. Groups are stacked vertically.
    dims : ndarray of int, shape (n_groups,)
        Dimensionalities of each observed group.

    Raises
    ------
    TypeError
        If ``data`` or ``dims`` is not a ndarray.
    ValueError
        If the sum of ``dims`` does not equal the number of rows in ``data``.

    Examples
    --------
    Create observation data with two groups (3 and 2 dimensions):

    >>> import numpy as np
    >>> from latents.data import ObsStatic
    >>> data = np.random.randn(5, 100)  # 5 total dims, 100 samples
    >>> dims = np.array([3, 2])  # Group 1 has 3 dims, group 2 has 2
    >>> Y = ObsStatic(data, dims)
    >>> Y
    ObsStatic(data.shape=(5, 100), dims=[3 2])

    Access data for each group separately:

    >>> groups = Y.get_groups()
    >>> groups[0].shape  # First group
    (3, 100)
    >>> groups[1].shape  # Second group
    (2, 100)
    """

    def __init__(
        self,
        data: np.ndarray,
        dims: np.ndarray,
    ):
        # Observed data
        if not isinstance(data, np.ndarray):
            msg = "data must be a numpy.ndarray."
            raise TypeError(msg)

        # Dimensionalities of each group
        if not isinstance(dims, np.ndarray):
            msg = "dims must be a numpy.ndarray."
            raise TypeError(msg)

        # Check that the dimensionalities of each group are consistent with
        # the shape of Y
        if np.sum(dims) != data.shape[0]:
            msg = "The sum of dims must equal the number of rows in data."
            raise ValueError(msg)

        self.dims = dims
        self.data = data

    def __repr__(self) -> str:
        return f"{type(self).__name__}(data.shape={self.data.shape}, dims={self.dims})"

    def get_groups(self) -> list[np.ndarray]:
        """Return a list of views of the observed data, one for each group.

        Returns
        -------
        list of ndarray
            Views of the observed data, one per group, length ``n_groups``.
        """
        return np.split(self.data, np.cumsum(self.dims)[:-1], axis=0)


class ObsTimeSeries:
    """Store and manipulate views of observed time series data.

    Stub for future implementation.

    Raises
    ------
    NotImplementedError
        Always raised; this class is a placeholder for future implementation.
    """

    def __init__(self) -> None:
        msg = "ObsTimeSeries not yet implemented"
        raise NotImplementedError(msg)
