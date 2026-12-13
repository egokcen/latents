"""Tests for performance workload preparation."""

import torch

from benchmarks.gfa.performance.workloads import simulate_observations
from latents.data import GroupLayout


_GROUP_LAYOUT = GroupLayout((2, 3))
_N_SAMPLES = 12


def _make_observations() -> torch.Tensor:
    """Draw a small workload with one seed."""
    return simulate_observations(
        _N_SAMPLES,
        _GROUP_LAYOUT,
        generating_latent_dim=2,
        signal_to_noise_ratio=1.0,
        seed=17,
    )


def test_returns_feature_last_observations() -> None:
    """The observation matrix places the grouped features on its last axis."""
    assert _make_observations().shape == (_N_SAMPLES, _GROUP_LAYOUT.dim)


def test_returns_double_precision_cpu_observations() -> None:
    """The workload starts on the CPU in double precision."""
    observations = _make_observations()

    assert observations.dtype == torch.float64
    assert observations.device.type == "cpu"


def test_seed_reproduces_observations() -> None:
    """Repeated calls with the same seed produce identical observations."""
    first = _make_observations()
    second = _make_observations()

    torch.testing.assert_close(first, second, rtol=0, atol=0)
