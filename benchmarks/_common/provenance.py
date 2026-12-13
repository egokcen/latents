"""Shared source and environment provenance for benchmark runs."""

import importlib.metadata
import platform
import subprocess
from pathlib import Path

import psutil
import torch

import latents

_REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
_CPU_INFO_PATH = Path("/proc/cpuinfo")


def collect_source_provenance() -> dict[str, object]:
    """Describe the Latents source used by a benchmark run.

    Returns
    -------
    dict of str to object
        JSON-compatible Git revision, worktree status, and Latents version.

    Raises
    ------
    subprocess.CalledProcessError
        If the repository revision or worktree status cannot be read.
    """
    commit = subprocess.run(
        ("git", "rev-parse", "HEAD"),
        cwd=_REPOSITORY_ROOT,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    status = subprocess.run(
        ("git", "status", "--porcelain"),
        cwd=_REPOSITORY_ROOT,
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    return {
        "git_commit": commit,
        "git_dirty": bool(status),
        "latents_version": latents.__version__,
    }


def collect_environment_provenance(
    *,
    device: torch.device | str,
) -> dict[str, object]:
    """Describe the software and hardware used by a benchmark run.

    Parameters
    ----------
    device : torch.device or str
        Device requested for benchmark computation.

    Returns
    -------
    dict of str to object
        JSON-compatible software, operating-system, hardware, and device details.
        The central processing unit (CPU) model is `None` when unavailable.
    """
    resolved_device = torch.device(device)
    return {
        "software": {
            "python": platform.python_version(),
            "torch": str(torch.__version__),
            "numpy": importlib.metadata.version("numpy"),
            "scipy": importlib.metadata.version("scipy"),
            "joblib": importlib.metadata.version("joblib"),
        },
        "operating_system": {
            "system": platform.system(),
            "release": platform.release(),
            "platform": platform.platform(),
        },
        "hardware": {
            "machine": platform.machine(),
            "cpu_model": _cpu_model(),
            "cpu_count_physical": psutil.cpu_count(logical=False),
            "cpu_count_logical": psutil.cpu_count(logical=True),
            "memory_bytes": psutil.virtual_memory().total,
        },
        "device": _device_provenance(resolved_device),
    }


def _cpu_model() -> str | None:
    """Read the CPU model name reported by Linux when available."""
    # platform.processor() can report the architecture in place of a model name.
    try:
        cpu_info = _CPU_INFO_PATH.read_text(encoding="utf-8")
    except OSError:
        return None

    for line in cpu_info.splitlines():
        field, _, value = line.partition(":")
        if field.strip() == "model name" and value.strip():
            return value.strip()
    return None


def _device_provenance(device: torch.device) -> dict[str, object]:
    """Describe the requested computation device."""
    provenance: dict[str, object] = {"name": str(device), "type": device.type}
    if device.type == "cuda":
        index = (
            device.index if device.index is not None else torch.cuda.current_device()
        )
        provenance.update(
            {
                "index": index,
                "model": torch.cuda.get_device_name(index),
                "cuda_version": torch.version.cuda,
            }
        )
    return provenance
