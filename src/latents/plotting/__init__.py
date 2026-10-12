"""Visualization utilities for model components and analysis results."""

from latents.plotting.hinton import hinton_diagram
from latents.plotting.loading import plot_loading_mask, plot_loading_matrix

__all__ = [
    "hinton_diagram",
    "plot_loading_mask",
    "plot_loading_matrix",
]
