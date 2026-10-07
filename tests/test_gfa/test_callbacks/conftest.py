"""Shared fixtures for Group Factor Analysis callback tests."""

import pytest
import torch

from latents.data import GroupLayout
from latents.observation.gaussian import BayesianGaussianObservationPrior


@pytest.fixture
def cavi_observations() -> torch.Tensor:
    """Construct nonconstant observations for callback-driven solver runs."""
    return torch.tensor(
        [[1.0, 2.0, -1.0], [-1.0, 1.0, 2.0], [2.0, -2.0, 1.0], [0.0, 3.0, -2.0]],
        dtype=torch.float64,
    )


@pytest.fixture
def overcomplete_prior() -> BayesianGaussianObservationPrior:
    """Construct the shared overcomplete prior for callback solver runs."""
    return BayesianGaussianObservationPrior.homogeneous(
        GroupLayout((2, 1)),
        4,
        ard_shape=1.0,
        ard_rate=1.0,
        offset_precision=2.0,
        noise_precision_shape=1.0,
        noise_precision_rate=1.0,
        dtype=torch.float64,
    )
