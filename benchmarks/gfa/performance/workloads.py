"""Workload dimensions and simulated observations for performance studies."""

from dataclasses import dataclass

import torch

from benchmarks.gfa.simulation.generating_model import make_generating_prior
from latents.data import GroupLayout
from latents.gfa.simulation import GFASimulationConfiguration, simulate


@dataclass(frozen=True, slots=True)
class GFAWorkload:
    """Describe the shape of a group factor analysis fitting problem.

    Parameters
    ----------
    n_samples : int
        Number of observation samples.
    group_dims : tuple of int
        Number of observed features in each contiguous group.
    fitted_latent_dim : int
        Number of latent dimensions in the fitted model.
    """

    n_samples: int
    group_dims: tuple[int, ...]
    fitted_latent_dim: int

    @property
    def observation_dim(self) -> int:
        """Total observed dimensionality across groups."""
        return sum(self.group_dims)

    @property
    def n_groups(self) -> int:
        """Number of observation groups."""
        return len(self.group_dims)


def simulate_observations(
    n_samples: int,
    group_layout: GroupLayout,
    *,
    generating_latent_dim: int,
    signal_to_noise_ratio: float,
    seed: int,
) -> torch.Tensor:
    """Draw seeded, dense observations for a fitting workload.

    Parameters
    ----------
    n_samples : int
        Number of observation samples.
    group_layout : GroupLayout
        Layout of the generating observation groups.
    generating_latent_dim : int
        Number of latent dimensions used to generate the observations.
    signal_to_noise_ratio : float
        Target signal-to-noise ratio in each generating group.
    seed : int
        Seed passed to the simulator.

    Returns
    -------
    Tensor
        Double-precision observations on the central processing unit (CPU),
        with shape `(n_samples, group_layout.dim)`.
    """
    prior = make_generating_prior(group_layout, generating_latent_dim)
    configuration = GFASimulationConfiguration(
        n_samples=n_samples,
        signal_to_noise_ratio=signal_to_noise_ratio,
        seed=seed,
    )
    return simulate(configuration, prior).observations
