"""Shared SafeTensors serialization utilities."""

import json
import os
import tempfile
from pathlib import Path

import torch
from safetensors.torch import save_file as save_torch_file

from latents.data import GroupLayout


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


def _separate_shared_tensors(
    tensors: dict[str, torch.Tensor],
) -> dict[str, torch.Tensor]:
    """Copy subsequent fields that share storage with an earlier field."""
    separate = tensors.copy()
    seen: set[tuple[torch.device, int]] = set()
    for name, tensor in tensors.items():
        if tensor.numel() == 0:
            continue
        # Overlapping slices can start at different elements. Identify the
        # underlying allocation by its base address on the tensor's device.
        storage = (tensor.device, tensor.untyped_storage().data_ptr())
        if storage in seen:
            separate[name] = tensor.clone()
        else:
            seen.add(storage)
    return separate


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
    SafeTensors rejects overlapping fields. When fields share storage, the
    file preserves each field's values independently.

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
        save_torch_file(
            _separate_shared_tensors(tensors), temporary_path, metadata=metadata
        )
        os.replace(temporary_path, destination)
    finally:
        Path(temporary_path).unlink(missing_ok=True)
