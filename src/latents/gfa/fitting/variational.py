"""Variational state for group factor analysis."""

from dataclasses import dataclass

import torch

from latents.data import GroupLayout
from latents.observation.gaussian import BayesianGaussianObservationPosterior
from latents.state import StaticLatentPosterior


@dataclass(frozen=True, slots=True, eq=False)
class GFAVariationalState:
    """Represent one complete group factor analysis variational iterate.

    Parameters
    ----------
    observation_posterior : BayesianGaussianObservationPosterior
        Posterior over the shared Gaussian observation parameters.
    latent_posterior : StaticLatentPosterior
        Posterior over the dataset-specific latent variables.

    Raises
    ------
    TypeError
        If either component has an incompatible type.
    ValueError
        If the components have incompatible latent dimensions, dtypes, or
        devices.

    Notes
    -----
    This object contains only the mathematical variational iterate. Iteration
    counts, convergence history, and other execution metadata belong to solver
    state.
    """

    observation_posterior: BayesianGaussianObservationPosterior
    latent_posterior: StaticLatentPosterior

    def __post_init__(self) -> None:
        if not isinstance(
            self.observation_posterior, BayesianGaussianObservationPosterior
        ):
            msg = (
                "observation_posterior must be a "
                "BayesianGaussianObservationPosterior object."
            )
            raise TypeError(msg)
        if not isinstance(self.latent_posterior, StaticLatentPosterior):
            msg = "latent_posterior must be a StaticLatentPosterior object."
            raise TypeError(msg)

        if self.observation_posterior.latent_dim != self.latent_posterior.latent_dim:
            msg = "observation and latent posteriors must have the same latent_dim."
            raise ValueError(msg)
        if (
            self.observation_posterior.loading.mean.dtype
            != self.latent_posterior.mean.dtype
        ):
            msg = "observation and latent posteriors must have identical dtypes."
            raise ValueError(msg)
        if (
            self.observation_posterior.loading.mean.device
            != self.latent_posterior.mean.device
        ):
            msg = "observation and latent posteriors must be on the same device."
            raise ValueError(msg)

    @property
    def group_layout(self) -> GroupLayout:
        """Contiguous observation-group layout."""
        return self.observation_posterior.group_layout

    @property
    def observation_dim(self) -> int:
        """Dimensionality of the observation space."""
        return self.observation_posterior.observation_dim

    @property
    def latent_dim(self) -> int:
        """Dimensionality of the latent space."""
        return self.latent_posterior.latent_dim

    @property
    def n_samples(self) -> int:
        """Number of samples represented by the latent posterior."""
        return self.latent_posterior.n_samples

    @property
    def dtype(self) -> torch.dtype:
        """Floating-point dtype shared by the variational tensors."""
        return self.latent_posterior.mean.dtype

    @property
    def device(self) -> torch.device:
        """Device shared by the variational tensors."""
        return self.latent_posterior.mean.device
