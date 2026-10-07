"""Hierarchical priors for Gaussian observation models."""

import math
from dataclasses import dataclass
from typing import Self

import torch

from latents.data import GroupLayout
from latents.observation.gaussian.parameters import (
    BayesianGaussianObservationSample,
    GaussianObservationParams,
)


@dataclass(frozen=True, slots=True, eq=False)
class BayesianGaussianObservationPrior:
    """Store prior hyperparameters for a Bayesian Gaussian observation model.

    Parameters
    ----------
    group_layout : GroupLayout
        Contiguous observation-group layout.
    ard_shape : Tensor of float, shape (n_groups, latent_dim)
        Gamma shape parameters for Automatic Relevance Determination (ARD).
    ard_rate : Tensor of float, shape (n_groups, latent_dim)
        Gamma rate parameters for ARD.
    offset_precision : Tensor of float, shape (observation_dim,)
        Precisions of independent, zero-mean Gaussian offset priors.
    noise_precision_shape : Tensor of float, shape (observation_dim,)
        Gamma shape parameters for independent observation-noise precisions.
    noise_precision_rate : Tensor of float, shape (observation_dim,)
        Gamma rate parameters for independent observation-noise precisions.
    loading_mask : Tensor of bool, shape (n_groups, latent_dim)
        Exact loading-block activity mask. `True` denotes an active block.

    Raises
    ------
    TypeError
        If `group_layout` or a tensor parameter has an incompatible type.
    ValueError
        If parameter shapes, dtypes, or devices are incompatible.

    Notes
    -----
    The constructor assumes that floating-point parameter values are positive and
    finite. Prior factories are responsible for preserving those mathematical
    constraints without adding accelerator synchronization during construction.
    """

    group_layout: GroupLayout
    ard_shape: torch.Tensor
    ard_rate: torch.Tensor
    offset_precision: torch.Tensor
    noise_precision_shape: torch.Tensor
    noise_precision_rate: torch.Tensor
    loading_mask: torch.Tensor

    def __post_init__(self) -> None:
        if not isinstance(self.group_layout, GroupLayout):
            msg = "group_layout must be a GroupLayout object."
            raise TypeError(msg)

        floating_parameters = (
            ("ard_shape", self.ard_shape),
            ("ard_rate", self.ard_rate),
            ("offset_precision", self.offset_precision),
            ("noise_precision_shape", self.noise_precision_shape),
            ("noise_precision_rate", self.noise_precision_rate),
        )
        for name, tensor in floating_parameters:
            if not isinstance(tensor, torch.Tensor):
                msg = f"{name} must be a torch.Tensor."
                raise TypeError(msg)
            if not torch.is_floating_point(tensor):
                msg = f"{name} must be a floating-point tensor."
                raise TypeError(msg)

        if not isinstance(self.loading_mask, torch.Tensor):
            msg = "loading_mask must be a torch.Tensor."
            raise TypeError(msg)
        if self.loading_mask.dtype != torch.bool:
            msg = "loading_mask must have Boolean dtype."
            raise TypeError(msg)

        if (
            self.ard_shape.ndim != 2
            or self.ard_shape.shape[0] != self.group_layout.n_groups
        ):
            msg = "ard_shape must have shape (n_groups, latent_dim)."
            raise ValueError(msg)
        if self.ard_shape.shape[1] == 0:
            msg = "ard_shape must contain at least one latent dimension."
            raise ValueError(msg)
        if self.ard_rate.shape != self.ard_shape.shape:
            msg = "ard_rate and ard_shape must have identical shapes."
            raise ValueError(msg)
        if self.loading_mask.shape != self.ard_shape.shape:
            msg = "loading_mask and ard_shape must have identical shapes."
            raise ValueError(msg)

        observation_shape = (self.group_layout.dim,)
        observation_parameters = (
            ("offset_precision", self.offset_precision),
            ("noise_precision_shape", self.noise_precision_shape),
            ("noise_precision_rate", self.noise_precision_rate),
        )
        for name, tensor in observation_parameters:
            if tensor.shape != observation_shape:
                msg = f"{name} must have shape (observation_dim,)."
                raise ValueError(msg)

        for name, tensor in floating_parameters[1:]:
            if tensor.dtype != self.ard_shape.dtype:
                msg = f"{name} and ard_shape must have identical dtypes."
                raise ValueError(msg)
            if tensor.device != self.ard_shape.device:
                msg = f"{name} and ard_shape must be on the same device."
                raise ValueError(msg)
        if self.loading_mask.device != self.ard_shape.device:
            msg = "loading_mask and ard_shape must be on the same device."
            raise ValueError(msg)

    @classmethod
    def homogeneous(
        cls,
        group_layout: GroupLayout,
        latent_dim: int,
        *,
        ard_shape: float,
        ard_rate: float,
        offset_precision: float,
        noise_precision_shape: float,
        noise_precision_rate: float,
        dtype: torch.dtype = torch.float64,
        device: torch.device | str | None = None,
    ) -> Self:
        """Construct a prior from shared scalar hyperparameters.

        Parameters
        ----------
        group_layout : GroupLayout
            Contiguous observation-group layout.
        latent_dim : int
            Latent dimensionality. Must be positive.
        ard_shape : float
            Shared Gamma shape parameter for ARD.
        ard_rate : float
            Shared Gamma rate parameter for ARD.
        offset_precision : float
            Shared precision of the zero-mean Gaussian offset priors.
        noise_precision_shape : float
            Shared Gamma shape parameter for observation-noise precisions.
        noise_precision_rate : float
            Shared Gamma rate parameter for observation-noise precisions.
        dtype : torch.dtype, default torch.float64
            Floating-point dtype of the prior tensors.
        device : torch.device or str or None, default None
            Device of the prior tensors. `None` uses PyTorch's default device.

        Returns
        -------
        BayesianGaussianObservationPrior
            Prior with explicit group, latent, and observation dimensions.

        Raises
        ------
        TypeError
            If `latent_dim`, a scalar hyperparameter, or `dtype` has an incompatible
            type.
        ValueError
            If `latent_dim` or a scalar hyperparameter is not positive and finite.
        """
        if not isinstance(group_layout, GroupLayout):
            msg = "group_layout must be a GroupLayout object."
            raise TypeError(msg)
        if type(latent_dim) is not int:
            msg = "latent_dim must be an integer."
            raise TypeError(msg)
        if latent_dim <= 0:
            msg = "latent_dim must be positive."
            raise ValueError(msg)
        if not isinstance(dtype, torch.dtype) or not dtype.is_floating_point:
            msg = "dtype must be a floating-point torch.dtype."
            raise TypeError(msg)

        hyperparameters = (
            ("ard_shape", ard_shape),
            ("ard_rate", ard_rate),
            ("offset_precision", offset_precision),
            ("noise_precision_shape", noise_precision_shape),
            ("noise_precision_rate", noise_precision_rate),
        )
        for name, value in hyperparameters:
            if type(value) not in (int, float):
                msg = f"{name} must be a number."
                raise TypeError(msg)
            if not math.isfinite(value) or value <= 0:
                msg = f"{name} must be positive and finite."
                raise ValueError(msg)

        tensor_options = {"dtype": dtype, "device": device}
        group_latent_shape = (group_layout.n_groups, latent_dim)
        observation_shape = (group_layout.dim,)
        return cls(
            group_layout=group_layout,
            ard_shape=torch.full(group_latent_shape, ard_shape, **tensor_options),
            ard_rate=torch.full(group_latent_shape, ard_rate, **tensor_options),
            offset_precision=torch.full(
                observation_shape, offset_precision, **tensor_options
            ),
            noise_precision_shape=torch.full(
                observation_shape, noise_precision_shape, **tensor_options
            ),
            noise_precision_rate=torch.full(
                observation_shape, noise_precision_rate, **tensor_options
            ),
            loading_mask=torch.ones(
                group_latent_shape,
                dtype=torch.bool,
                device=device,
            ),
        )

    @classmethod
    def structured(
        cls,
        group_layout: GroupLayout,
        *,
        ard_shape: torch.Tensor,
        ard_rate: torch.Tensor,
        offset_precision: torch.Tensor,
        noise_precision_shape: torch.Tensor,
        noise_precision_rate: torch.Tensor,
        loading_mask: torch.Tensor | None = None,
    ) -> Self:
        """Construct a prior from structured tensor hyperparameters.

        Parameters
        ----------
        group_layout : GroupLayout
            Contiguous observation-group layout.
        ard_shape : Tensor of float, shape (n_groups, latent_dim)
            Gamma shape parameters for ARD. Positive infinity marks a loading
            block as structurally inactive.
        ard_rate : Tensor of float, shape (n_groups, latent_dim)
            Gamma rate parameters for ARD.
        offset_precision : Tensor of float, shape (observation_dim,)
            Precisions of independent, zero-mean Gaussian offset priors.
        noise_precision_shape : Tensor of float, shape (observation_dim,)
            Gamma shape parameters for observation-noise precisions.
        noise_precision_rate : Tensor of float, shape (observation_dim,)
            Gamma rate parameters for observation-noise precisions.
        loading_mask : Tensor of bool or None, optional
            Exact loading-block activity mask with shape
            `(n_groups, latent_dim)`. When both representations are provided, a
            block is active only when its mask entry is `True` and its ARD shape
            is finite.

        Returns
        -------
        BayesianGaussianObservationPrior
            Prior containing only finite numerical hyperparameters.

        Raises
        ------
        TypeError
            If `group_layout`, the ARD parameters, or the loading mask has an
            incompatible type.
        ValueError
            If ARD parameter or loading-mask shapes, dtypes, or devices are
            incompatible.

        Notes
        -----
        Inactive ARD shape and rate entries are replaced with one. These finite
        placeholders are numerically inert: inference and evidence calculations
        must exclude entries for which `loading_mask` is `False`.

        Finite floating-point values are assumed to be positive. The constructor
        avoids value-based validation that would synchronize an accelerator.
        """
        if not isinstance(group_layout, GroupLayout):
            msg = "group_layout must be a GroupLayout object."
            raise TypeError(msg)
        for name, tensor in (("ard_shape", ard_shape), ("ard_rate", ard_rate)):
            if not isinstance(tensor, torch.Tensor):
                msg = f"{name} must be a torch.Tensor."
                raise TypeError(msg)
            if not torch.is_floating_point(tensor):
                msg = f"{name} must be a floating-point tensor."
                raise TypeError(msg)
        if ard_shape.ndim != 2 or ard_shape.shape[0] != group_layout.n_groups:
            msg = "ard_shape must have shape (n_groups, latent_dim)."
            raise ValueError(msg)
        if ard_shape.shape[1] == 0:
            msg = "ard_shape must contain at least one latent dimension."
            raise ValueError(msg)
        if ard_rate.shape != ard_shape.shape:
            msg = "ard_rate and ard_shape must have identical shapes."
            raise ValueError(msg)
        if ard_rate.dtype != ard_shape.dtype:
            msg = "ard_rate and ard_shape must have identical dtypes."
            raise ValueError(msg)
        if ard_rate.device != ard_shape.device:
            msg = "ard_rate and ard_shape must be on the same device."
            raise ValueError(msg)

        infinity_mask = torch.isposinf(ard_shape)
        if loading_mask is None:
            active_mask = ~infinity_mask
        else:
            if not isinstance(loading_mask, torch.Tensor):
                msg = "loading_mask must be a torch.Tensor."
                raise TypeError(msg)
            if loading_mask.dtype != torch.bool:
                msg = "loading_mask must have Boolean dtype."
                raise TypeError(msg)
            if loading_mask.shape != ard_shape.shape:
                msg = "loading_mask and ard_shape must have identical shapes."
                raise ValueError(msg)
            if loading_mask.device != ard_shape.device:
                msg = "loading_mask and ard_shape must be on the same device."
                raise ValueError(msg)
            active_mask = loading_mask & ~infinity_mask

        return cls(
            group_layout=group_layout,
            ard_shape=torch.where(active_mask, ard_shape, torch.ones_like(ard_shape)),
            ard_rate=torch.where(active_mask, ard_rate, torch.ones_like(ard_rate)),
            offset_precision=offset_precision,
            noise_precision_shape=noise_precision_shape,
            noise_precision_rate=noise_precision_rate,
            loading_mask=active_mask,
        )

    @property
    def observation_dim(self) -> int:
        """Dimensionality of the observation space."""
        return self.group_layout.dim

    @property
    def latent_dim(self) -> int:
        """Dimensionality of the latent space."""
        return self.ard_shape.shape[1]

    def sample(
        self,
        sample_shape: torch.Size | tuple[int, ...] | list[int] = (),
        *,
        generator: torch.Generator | None = None,
    ) -> BayesianGaussianObservationSample:
        """Draw complete observation parameters without tracking gradients.

        Parameters
        ----------
        sample_shape : torch.Size or sequence of int, optional
            Leading dimensions of independent parameter draws.
        generator : torch.Generator, optional
            Random-number generator used for every component draw. Its device
            must match the prior parameter device.

        Returns
        -------
        BayesianGaussianObservationSample
            Sampled likelihood parameters and Automatic Relevance Determination
            (ARD) values.
        """
        with torch.no_grad():
            return self.rsample(sample_shape, generator=generator)

    def rsample(
        self,
        sample_shape: torch.Size | tuple[int, ...] | list[int] = (),
        *,
        generator: torch.Generator | None = None,
    ) -> BayesianGaussianObservationSample:
        """Draw complete reparameterized observation parameters.

        Parameters
        ----------
        sample_shape : torch.Size or sequence of int, optional
            Leading dimensions of independent parameter draws.
        generator : torch.Generator, optional
            Random-number generator used for every component draw. Its device
            must match the prior parameter device.

        Returns
        -------
        BayesianGaussianObservationSample
            Sampled likelihood parameters and ARD values that preserve autograd
            connectivity to active prior hyperparameters.

        Notes
        -----
        Loadings are sampled conditionally on the ARD draw from the same returned
        sample. Other parameter components are mutually independent under the
        prior.
        """
        sample_shape = torch.Size(sample_shape)
        ard_distribution = torch.distributions.Gamma(
            concentration=self.ard_shape,
            rate=self.ard_rate,
            validate_args=False,
        )
        ard = ard_distribution.rsample(sample_shape, generator=generator)

        # Repeat each group's ARD draw across the observation rows assigned to
        # that group. Concatenation materializes only the precision matrix needed
        # to scale the loading noise.
        # ard: (*sample_shape, n_groups, latent_dim)
        #     -> loading_precision: (*sample_shape, observation_dim, latent_dim)
        loading_precision = torch.cat(
            tuple(
                ard[..., group_index : group_index + 1, :].expand(
                    *sample_shape,
                    group_dim,
                    self.latent_dim,
                )
                for group_index, group_dim in enumerate(self.group_layout.dims)
            ),
            dim=-2,
        )
        loading_noise = torch.randn(
            *sample_shape,
            self.observation_dim,
            self.latent_dim,
            dtype=self.ard_shape.dtype,
            device=self.ard_shape.device,
            generator=generator,
        )
        loading = loading_noise * loading_precision.rsqrt()

        offset_noise = torch.randn(
            *sample_shape,
            self.observation_dim,
            dtype=self.ard_shape.dtype,
            device=self.ard_shape.device,
            generator=generator,
        )
        offset = offset_noise * self.offset_precision.rsqrt()

        noise_precision_distribution = torch.distributions.Gamma(
            concentration=self.noise_precision_shape,
            rate=self.noise_precision_rate,
            validate_args=False,
        )
        noise_precision = noise_precision_distribution.rsample(
            sample_shape,
            generator=generator,
        )

        return BayesianGaussianObservationSample(
            group_layout=self.group_layout,
            params=GaussianObservationParams(
                loading=loading,
                offset=offset,
                noise_precision=noise_precision,
            ),
            ard=ard,
            loading_mask=self.loading_mask,
        )
