"""Visualization utilities for group factor analysis (GFA) results."""

from latents.gfa.plotting.dimension_types import (
    plot_dimensionality_by_type,
    plot_shared_variance_fraction_by_type,
)
from latents.gfa.plotting.group_pairs import (
    plot_pair_dimensionality,
    plot_pair_shared_variance_fraction,
    plot_pairwise_dimensionality,
    plot_pairwise_shared_variance_fraction,
)

__all__ = [
    "plot_dimensionality_by_type",
    "plot_pair_dimensionality",
    "plot_pair_shared_variance_fraction",
    "plot_pairwise_dimensionality",
    "plot_pairwise_shared_variance_fraction",
    "plot_shared_variance_fraction_by_type",
]
