"""Simulation tools for group factor analysis."""

import math
from contextlib import nullcontext
from dataclasses import dataclass

import torch

from latents.observation.gaussian import (
    BayesianGaussianObservationPrior,
    BayesianGaussianObservationSample,
    adjust_signal_to_noise_ratio,
    sample_observations,
)
from latents.state import StaticLatentPrior


@dataclass(frozen=True, slots=True, eq=False)
class GFASimulationConfiguration:
    """Configure a group factor analysis simulation.

    Parameters
    ----------
    n_samples : int
        Positive number of data samples in each simulated dataset.
    sample_shape : torch.Size or tuple of int, default ()
        Leading dimensions indexing independent simulated datasets. Dimension
        sizes must be nonnegative.
    signal_to_noise_ratio : float, Tensor, or None, default None
        Optional positive target signal-to-noise ratio. A scalar applies to all
        groups and simulated datasets. A tensor may have shape `()`,
        `(n_groups,)`, or `(*sample_shape, n_groups)`. A positive target requires
        at least one active loading in every group. `None` preserves the noise
        precisions drawn from the observation prior.
    seed : int or None, default None
        Nonnegative seed used to construct the simulation's local random-number
        generator. `None` uses PyTorch's default generator.

    Raises
    ------
    TypeError
        If a field has an incompatible type.
    ValueError
        If a dimension, Python float signal-to-noise ratio, or seed falls
        outside its documented range, or if a tensor signal-to-noise ratio has
        an incompatible shape.

    Notes
    -----
    Tensor signal-to-noise ratio values are assumed to be positive and finite.
    Simulation checks the tensor's group count, dtype, and device against the
    observation prior before drawing parameters.
    """

    n_samples: int
    sample_shape: torch.Size | tuple[int, ...] = ()
    signal_to_noise_ratio: float | torch.Tensor | None = None
    seed: int | None = None

    def __post_init__(self) -> None:
        if type(self.n_samples) is not int:
            msg = "n_samples must be an integer."
            raise TypeError(msg)
        if self.n_samples <= 0:
            msg = "n_samples must be positive."
            raise ValueError(msg)

        if not isinstance(self.sample_shape, (tuple, torch.Size)):
            msg = "sample_shape must be a tuple or torch.Size."
            raise TypeError(msg)
        for dimension in self.sample_shape:
            if type(dimension) is not int:
                msg = "sample_shape must contain only integers."
                raise TypeError(msg)
            if dimension < 0:
                msg = "sample_shape dimensions must be nonnegative."
                raise ValueError(msg)
        # Store one canonical shape type so downstream shape comparisons are exact.
        object.__setattr__(self, "sample_shape", torch.Size(self.sample_shape))

        target = self.signal_to_noise_ratio
        if type(target) is float:
            if not math.isfinite(target) or target <= 0:
                msg = "signal_to_noise_ratio must be positive and finite."
                raise ValueError(msg)
        elif isinstance(target, torch.Tensor):
            if not torch.is_floating_point(target):
                msg = "signal_to_noise_ratio must be a floating-point tensor."
                raise TypeError(msg)
            group_shape = target.ndim == 1 and target.shape[0] > 0
            batched_group_shape = (
                target.ndim == len(self.sample_shape) + 1
                and target.shape[:-1] == self.sample_shape
                and target.shape[-1] > 0
            )
            if target.ndim != 0 and not group_shape and not batched_group_shape:
                msg = (
                    "signal_to_noise_ratio must have shape (), (n_groups,), or "
                    "(*sample_shape, n_groups)."
                )
                raise ValueError(msg)
        elif target is not None:
            msg = "signal_to_noise_ratio must be a float, torch.Tensor, or None."
            raise TypeError(msg)

        if self.seed is not None:
            if type(self.seed) is not int:
                msg = "seed must be an integer or None."
                raise TypeError(msg)
            if self.seed < 0:
                msg = "seed must be nonnegative."
                raise ValueError(msg)


def _validate_target_tensor(
    target: torch.Tensor, prior: BayesianGaussianObservationPrior
) -> None:
    """Check the target tensor against the prior's groups, dtype, and device."""
    if target.ndim > 0 and target.shape[-1] != prior.group_layout.n_groups:
        msg = "signal_to_noise_ratio must have final dimension n_groups."
        raise ValueError(msg)
    if target.dtype != prior.ard_shape.dtype:
        msg = "signal_to_noise_ratio and prior must have identical dtypes."
        raise ValueError(msg)
    if target.device != prior.ard_shape.device:
        msg = "signal_to_noise_ratio and prior must be on the same device."
        raise ValueError(msg)


def validate_simulation_inputs(
    configuration: GFASimulationConfiguration,
    prior: BayesianGaussianObservationPrior,
) -> None:
    """Check whether the observation prior supports the simulation settings.

    Parameters
    ----------
    configuration : GFASimulationConfiguration
        Simulation settings, including the optional target signal-to-noise ratio.
    prior : BayesianGaussianObservationPrior
        Observation prior defining the groups and their active loadings.

    Raises
    ------
    ValueError
        If the target tensor is incompatible with the prior or a positive
        target is requested for a group with no active loadings.
    """
    target = configuration.signal_to_noise_ratio
    if target is None:
        return
    if isinstance(target, torch.Tensor):
        _validate_target_tensor(target, prior)

    # Each mask row describes one group. With no active loadings, its signal
    # variance is zero regardless of how much we reduce the observation noise.
    if not prior.loading_mask.any(dim=1).all().item():
        msg = (
            "A positive signal_to_noise_ratio requires at least one active loading "
            "in every group. Use signal_to_noise_ratio=None to keep the noise "
            "precisions drawn from the prior."
        )
        raise ValueError(msg)


@dataclass(frozen=True, slots=True, eq=False)
class GFASimulationResult:
    """Store the complete output of a group factor analysis simulation.

    Parameters
    ----------
    configuration : GFASimulationConfiguration
        Experimental design and reproducibility settings.
    prior : BayesianGaussianObservationPrior
        Observation-model prior used to generate the parameters.
    observation_parameters : BayesianGaussianObservationSample
        Sampled observation-model parameters.
    latent_variables : Tensor of float
        Sampled latent variables in feature-last form, with shape
        `(*sample_shape, n_samples, latent_dim)`.
    observations : Tensor of float
        Simulated observations in feature-last form, with shape
        `(*sample_shape, n_samples, observation_dim)`.

    Raises
    ------
    TypeError
        If a field has an incompatible type or tensor dtype.
    ValueError
        If layouts, shapes, dtypes, or devices are incompatible.

    Notes
    -----
    Fields are stored without copying or detaching tensors. A differentiable
    simulation therefore remains connected to its upstream tensor inputs.
    """

    configuration: GFASimulationConfiguration
    prior: BayesianGaussianObservationPrior
    observation_parameters: BayesianGaussianObservationSample
    latent_variables: torch.Tensor
    observations: torch.Tensor

    def __post_init__(self) -> None:
        if not isinstance(self.configuration, GFASimulationConfiguration):
            msg = "configuration must be a GFASimulationConfiguration object."
            raise TypeError(msg)
        if not isinstance(self.prior, BayesianGaussianObservationPrior):
            msg = "prior must be a BayesianGaussianObservationPrior object."
            raise TypeError(msg)
        if not isinstance(
            self.observation_parameters,
            BayesianGaussianObservationSample,
        ):
            msg = (
                "observation_parameters must be a "
                "BayesianGaussianObservationSample object."
            )
            raise TypeError(msg)
        for name in ("latent_variables", "observations"):
            tensor = getattr(self, name)
            if not isinstance(tensor, torch.Tensor):
                msg = f"{name} must be a torch.Tensor."
                raise TypeError(msg)
            if not torch.is_floating_point(tensor):
                msg = f"{name} must be a floating-point tensor."
                raise TypeError(msg)

        if self.observation_parameters.group_layout != self.prior.group_layout:
            msg = "observation_parameters and prior must have the same group layout."
            raise ValueError(msg)
        if self.observation_parameters.latent_dim != self.prior.latent_dim:
            msg = (
                "observation_parameters and prior must have the same latent dimension."
            )
            raise ValueError(msg)
        if self.observation_parameters.batch_shape != self.configuration.sample_shape:
            msg = "observation_parameters must have batch shape sample_shape."
            raise ValueError(msg)

        expected_latent_shape = (
            *self.configuration.sample_shape,
            self.configuration.n_samples,
            self.prior.latent_dim,
        )
        if self.latent_variables.shape != expected_latent_shape:
            msg = (
                "latent_variables must have shape "
                "(*sample_shape, n_samples, latent_dim)."
            )
            raise ValueError(msg)
        expected_observation_shape = (
            *self.configuration.sample_shape,
            self.configuration.n_samples,
            self.prior.observation_dim,
        )
        if self.observations.shape != expected_observation_shape:
            msg = (
                "observations must have shape "
                "(*sample_shape, n_samples, observation_dim)."
            )
            raise ValueError(msg)

        reference = self.prior.ard_shape
        tensor_fields = (
            ("observation_parameters", self.observation_parameters.params.loading),
            ("latent_variables", self.latent_variables),
            ("observations", self.observations),
        )
        for name, tensor in tensor_fields:
            if tensor.dtype != reference.dtype:
                msg = f"{name} and prior must have identical dtypes."
                raise ValueError(msg)
            if tensor.device != reference.device:
                msg = f"{name} and prior must be on the same device."
                raise ValueError(msg)

        target = self.configuration.signal_to_noise_ratio
        if isinstance(target, torch.Tensor):
            _validate_target_tensor(target, self.prior)


def simulate(
    configuration: GFASimulationConfiguration,
    prior: BayesianGaussianObservationPrior,
    *,
    reparameterized: bool = False,
) -> GFASimulationResult:
    """Generate datasets from a group factor analysis model.

    Parameters
    ----------
    configuration : GFASimulationConfiguration
        Dataset shape, signal-to-noise ratio, and reproducibility settings.
    prior : BayesianGaussianObservationPrior
        Observation-model prior defining the group layout, latent
        dimensionality, and parameter distributions.
    reparameterized : bool, default False
        If `True`, use reparameterized parameter draws that can retain gradients
        to the prior hyperparameters. If `False`, disable gradient tracking for
        the complete simulation.

    Returns
    -------
    GFASimulationResult
        Sampled observation parameters, latent variables, and observations,
        together with their generating configuration and prior.

    Raises
    ------
    ValueError
        If the target signal-to-noise ratio is incompatible with the prior's
        group count, dtype, or device, or a group has no active loadings
        when a target is requested.

    Notes
    -----
    A configured seed initializes a local generator on the prior's device and
    does not modify PyTorch's global random-number generator. `seed=None` uses
    the device's default generator.

    Reparameterized simulation preserves autograd connectivity only when the
    caller has gradient tracking enabled.
    """
    validate_simulation_inputs(configuration, prior)

    generator = None
    if configuration.seed is not None:
        generator = torch.Generator(device=prior.ard_shape.device).manual_seed(
            configuration.seed
        )

    # Ordinary scientific simulations should not retain a graph, including when
    # the signal-to-noise ratio is supplied as a differentiable tensor.
    gradient_context = nullcontext() if reparameterized else torch.no_grad()
    with gradient_context:
        parameter_sampler = prior.rsample if reparameterized else prior.sample
        observation_parameters = parameter_sampler(
            configuration.sample_shape,
            generator=generator,
        )
        target = configuration.signal_to_noise_ratio
        if target is not None:
            observation_parameters = adjust_signal_to_noise_ratio(
                observation_parameters,
                target,
            )

        latent_variables = StaticLatentPrior().sample(
            n_samples=configuration.n_samples,
            latent_dim=prior.latent_dim,
            sample_shape=configuration.sample_shape,
            generator=generator,
            dtype=prior.ard_shape.dtype,
            device=prior.ard_shape.device,
        )
        observations = sample_observations(
            latent_variables,
            observation_parameters.params,
            generator=generator,
        )

    return GFASimulationResult(
        configuration=configuration,
        prior=prior,
        observation_parameters=observation_parameters,
        latent_variables=latent_variables,
        observations=observations,
    )
