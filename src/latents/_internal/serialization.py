"""Shared SafeTensors serialization utilities."""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path

import numpy as np
import torch
from safetensors.numpy import save_file as save_numpy_file
from safetensors.torch import save_file as save_torch_file

from latents.data import GroupLayout


def as_contiguous(array: np.ndarray) -> np.ndarray:
    """Return a C-contiguous view or copy of ``array``.

    safetensors requires contiguous, dense arrays: since 0.8.0 its numpy
    binding serializes straight from ``ndarray.ctypes.data`` for zero-copy
    writes, ignoring strides. A non-contiguous array is therefore written as
    a raw buffer read under the *view's* shape, silently reordering elements
    (e.g. an F-contiguous array round-trips transposed). Earlier versions
    routed through ``tobytes()``, which always emitted C order and hid the
    requirement.

    Non-contiguous arrays arise naturally here: column indexing such as
    ``mean[:, x_indices]`` during ARD pruning returns F-contiguous results.

    Parameters
    ----------
    array : ndarray
        Array to normalize.

    Returns
    -------
    ndarray
        ``array`` itself if already C-contiguous, else a C-contiguous copy.

    Notes
    -----
    The contiguity check is not merely an optimization: ``np.ascontiguousarray``
    promotes 0-d arrays to shape ``(1,)``, which would corrupt scalars stored
    as tensors. 0-d arrays are always contiguous, so the check skips them.
    """
    return array if array.flags.c_contiguous else np.ascontiguousarray(array)


def save_tensors(
    tensors: dict[str, np.ndarray],
    path: str | os.PathLike[str],
    metadata: dict[str, str],
) -> None:
    """Write ``tensors`` to a safetensors file, normalizing memory layout.

    Wraps :func:`safetensors.numpy.save_file`, applying :func:`as_contiguous`
    to every array. All safetensors writes in this package go through here so
    the contiguity requirement is enforced in one place.

    Parameters
    ----------
    tensors : dict of str to ndarray
        Arrays to serialize, keyed by name.
    path : str or PathLike
        Output file path (conventionally ends in .safetensors).
    metadata : dict of str to str
        String metadata stored alongside the tensors.
    """
    save_numpy_file(
        {k: as_contiguous(v) for k, v in tensors.items()}, path, metadata=metadata
    )


def contiguous_tensor(tensor: torch.Tensor) -> torch.Tensor:
    """Prepare a PyTorch tensor for SafeTensors persistence.

    Parameters
    ----------
    tensor : Tensor
        Tensor to prepare.

    Returns
    -------
    Tensor
        Tensor detached from its autograd graph and stored contiguously. Its
        dtype and device are unchanged.
    """
    return tensor.detach().contiguous()


def parse_group_layout(metadata: dict[str, str], *, artifact: str) -> GroupLayout:
    """Parse a group layout from artifact metadata.

    Parameters
    ----------
    metadata : dict of str to str
        SafeTensors metadata containing JSON-encoded `group_dims` and
        `group_names` fields.
    artifact : str
        Human-readable artifact name used in validation errors.

    Returns
    -------
    GroupLayout
        Validated group dimensions and optional names.

    Raises
    ------
    ValueError
        If the layout fields are missing, malformed, or invalid.
    """
    if "group_dims" not in metadata or "group_names" not in metadata:
        msg = f"{artifact} metadata is missing the group layout."
        raise ValueError(msg)

    dims = json.loads(metadata["group_dims"])
    names = json.loads(metadata["group_names"])
    if not isinstance(dims, list):
        msg = f"{artifact} group dimensions must be a JSON list."
        raise ValueError(msg)
    if names is not None and not isinstance(names, list):
        msg = f"{artifact} group names must be a JSON list or null."
        raise ValueError(msg)

    try:
        return GroupLayout(
            dims=tuple(dims),
            names=None if names is None else tuple(names),
        )
    except (TypeError, ValueError) as error:
        msg = f"{artifact} metadata contains an invalid group layout."
        raise ValueError(msg) from error


def atomic_save_file(
    tensors: dict[str, torch.Tensor],
    path: str | os.PathLike[str],
    metadata: dict[str, str],
) -> None:
    """Write a PyTorch SafeTensors file and atomically replace its destination.

    Parameters
    ----------
    tensors : dict of str to Tensor
        Dense tensor values keyed by their schema names.
    path : str or PathLike
        Destination file. Its parent directory must already exist.
    metadata : dict of str to str
        String metadata stored in the SafeTensors header.

    Notes
    -----
    The temporary file resides beside the destination so `os.replace` operates
    within one filesystem. Failure before replacement preserves any existing
    destination, and the `finally` block removes the temporary file when the
    process remains alive.
    """
    destination = Path(path)
    file_descriptor, temporary_path = tempfile.mkstemp(
        dir=destination.parent,
        prefix=f".{destination.name}.",
        suffix=".tmp",
    )
    os.close(file_descriptor)
    try:
        save_torch_file(tensors, temporary_path, metadata=metadata)
        os.replace(temporary_path, destination)
    finally:
        Path(temporary_path).unlink(missing_ok=True)
