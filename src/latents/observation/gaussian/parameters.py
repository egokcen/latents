"""Concrete parameters for Gaussian observation models."""

from dataclasses import dataclass

import torch


@dataclass(frozen=True, slots=True, eq=False)
class GaussianObservationParams:
    """Represent concrete parameters of a linear Gaussian observation model.

    Parameters
    ----------
    loading : Tensor of float, shape (*batch_shape, observation_dim, latent_dim)
        Loading matrix mapping latent variables into observation space.
    offset : Tensor of float, shape (*batch_shape, observation_dim)
        Observation offset.
    noise_precision : Tensor of float, shape (*batch_shape, observation_dim)
        Independent observation-noise precisions. Values must be positive and
        finite.

    Raises
    ------
    TypeError
        If any parameter is not a floating-point tensor.
    ValueError
        If parameter dimensions, dtypes, or devices are incompatible.

    Notes
    -----
    All three tensors have the same exact `batch_shape`. Each batch position
    represents one concrete parameter realization. An empty `batch_shape`
    represents a single parameter set.

    The constructor assumes that tensor values are finite and noise precisions are
    positive. Parameter-producing code is responsible for preserving those
    mathematical constraints without adding accelerator synchronization during
    construction.

    Examples
    --------
    >>> import torch
    >>> from latents.observation.gaussian import GaussianObservationParams
    >>> params = GaussianObservationParams(
    ...     loading=torch.zeros(5, 2),
    ...     offset=torch.zeros(5),
    ...     noise_precision=torch.ones(5),
    ... )
    >>> params.observation_dim, params.latent_dim
    (5, 2)
    """

    loading: torch.Tensor
    offset: torch.Tensor
    noise_precision: torch.Tensor

    def __post_init__(self) -> None:
        parameters = (
            ("loading", self.loading),
            ("offset", self.offset),
            ("noise_precision", self.noise_precision),
        )
        for name, tensor in parameters:
            if not isinstance(tensor, torch.Tensor):
                msg = f"{name} must be a torch.Tensor."
                raise TypeError(msg)
            if not torch.is_floating_point(tensor):
                msg = f"{name} must be a floating-point tensor."
                raise TypeError(msg)

        if self.loading.ndim < 2:
            msg = "loading must have shape (*batch_shape, observation_dim, latent_dim)."
            raise ValueError(msg)
        if self.offset.ndim < 1:
            msg = "offset must have shape (*batch_shape, observation_dim)."
            raise ValueError(msg)
        if self.noise_precision.ndim < 1:
            msg = "noise_precision must have shape (*batch_shape, observation_dim)."
            raise ValueError(msg)
        if self.loading.shape[-2] == 0 or self.loading.shape[-1] == 0:
            msg = "loading dimensions must be positive."
            raise ValueError(msg)

        if self.offset.shape[:-1] != self.batch_shape:
            msg = "offset and loading must have identical batch shapes."
            raise ValueError(msg)
        if self.noise_precision.shape[:-1] != self.batch_shape:
            msg = "noise_precision and loading must have identical batch shapes."
            raise ValueError(msg)
        if self.offset.shape[-1] != self.observation_dim:
            msg = "offset and loading must have the same observation dimension."
            raise ValueError(msg)
        if self.noise_precision.shape[-1] != self.observation_dim:
            msg = (
                "noise_precision and loading must have the same observation dimension."
            )
            raise ValueError(msg)

        for name, tensor in parameters[1:]:
            if tensor.dtype != self.loading.dtype:
                msg = f"{name} and loading must have identical dtypes."
                raise ValueError(msg)
            if tensor.device != self.loading.device:
                msg = f"{name} and loading must be on the same device."
                raise ValueError(msg)

    @property
    def observation_dim(self) -> int:
        """Dimensionality of the observation space."""
        return self.loading.shape[-2]

    @property
    def latent_dim(self) -> int:
        """Dimensionality of the latent space."""
        return self.loading.shape[-1]

    @property
    def batch_shape(self) -> torch.Size:
        """Leading dimensions indexing concrete parameter realizations."""
        return self.loading.shape[:-2]
