"""Latents: A library for latent variable modeling and dimensionality reduction."""

import contextlib
from importlib.metadata import PackageNotFoundError, version

from latents import (
    data,
    gfa,
    observation,
    plotting,
    state,
)

with contextlib.suppress(PackageNotFoundError):
    __version__ = version("latents")

__all__ = [
    "data",
    "gfa",
    "observation",
    "plotting",
    "state",
]
