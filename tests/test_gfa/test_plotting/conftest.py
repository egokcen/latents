"""Shared fixtures for group factor analysis plotting tests."""

import matplotlib
import matplotlib.pyplot as plt
import pytest
import torch

from latents.data import GroupLayout
from latents.gfa.analysis import DimensionalityResult, PairwiseDimensionalityResult

matplotlib.use("Agg")


@pytest.fixture(autouse=True)
def _close_figures():
    """Close Matplotlib figures after each test."""
    yield
    plt.close("all")


@pytest.fixture
def dimensionality_result() -> DimensionalityResult:
    """Construct a result with known exclusive group-membership types."""
    membership_types = torch.tensor(
        [
            [False, False, False],
            [True, False, False],
            [False, True, False],
            [False, False, True],
            [True, True, False],
            [False, True, True],
            [True, True, True],
        ],
    )
    type_counts = torch.tensor([2, 4, 2, 1, 3, 2, 1])
    latent_membership = torch.repeat_interleave(
        membership_types,
        type_counts,
        dim=0,
    )
    significant_latent_mask = latent_membership.T
    dimension_types, type_indices, counts = torch.unique(
        latent_membership,
        dim=0,
        return_inverse=True,
        return_counts=True,
    )
    latent_dim = latent_membership.shape[0]
    shared_variance_fraction = torch.full((3, latent_dim), 1 / latent_dim)
    shared_variance_fraction_by_type = torch.zeros(
        dimension_types.shape[0],
        3,
    ).index_add(0, type_indices, shared_variance_fraction.T)

    return DimensionalityResult(
        group_layout=GroupLayout(
            (2, 3, 4),
            names=("Group A", "Group B", "Group C"),
        ),
        method="posterior_predictive",
        shared_variance_threshold=0.02,
        signal_to_noise_ratio_threshold=0.001,
        shared_variance=shared_variance_fraction,
        shared_variance_fraction=shared_variance_fraction,
        signal_to_noise_ratio=torch.ones(3),
        significant_latent_mask=significant_latent_mask,
        dimension_types=dimension_types,
        counts=counts,
        shared_variance_fraction_by_type=shared_variance_fraction_by_type,
    )


@pytest.fixture
def pairwise_result() -> PairwiseDimensionalityResult:
    """Construct a three-group result with distinct pairwise overlaps."""
    return PairwiseDimensionalityResult(
        group_layout=GroupLayout(
            (2, 3, 4),
            names=("Group A", "Group B", "Group C"),
        ),
        method="posterior_predictive",
        shared_variance_threshold=0.02,
        signal_to_noise_ratio_threshold=0.001,
        pairs=torch.tensor([[0, 1], [0, 2], [1, 2]]),
        group_dimensionality=torch.tensor([5, 4, 3]),
        shared_dimensionality=torch.tensor([2, 1, 3]),
        shared_variance_fraction=torch.tensor(
            [[0.4, 0.5], [0.2, 0.3], [0.6, 0.7]],
        ),
    )
