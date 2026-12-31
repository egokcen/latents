"""Shared data-layout metadata for latent-variable models."""

from dataclasses import dataclass
from itertools import accumulate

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
    >>> group_layout = GroupLayout((2, 3))
    >>> groups = group_layout.split(torch.zeros(10, 5))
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
