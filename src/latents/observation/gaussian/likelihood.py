"""Conditional likelihood functions for Gaussian observations."""

import torch

from latents.observation.gaussian.parameters import GaussianObservationParams


def conditional_mean(
    latent_variables: torch.Tensor,
    params: GaussianObservationParams,
) -> torch.Tensor:
    """Map latent variables to conditional observation means.

    Parameters
    ----------
    latent_variables : Tensor of float, shape (..., latent_dim)
        Latent-variable values in feature-last form.
    params : GaussianObservationParams
        Concrete Gaussian observation parameters.

    Returns
    -------
    Tensor, shape (..., observation_dim)
        Conditional observation means.

    Raises
    ------
    TypeError
        If `latent_variables` is not a floating-point tensor or `params` is not a
        `GaussianObservationParams` instance.
    ValueError
        If the latent-variable dimension, dtype, or device is incompatible with
        `params`.
    """
    if not isinstance(params, GaussianObservationParams):
        msg = "params must be a GaussianObservationParams object."
        raise TypeError(msg)
    if not isinstance(latent_variables, torch.Tensor):
        msg = "latent_variables must be a torch.Tensor."
        raise TypeError(msg)
    if not torch.is_floating_point(latent_variables):
        msg = "latent_variables must be a floating-point tensor."
        raise TypeError(msg)
    if latent_variables.ndim < 1 or latent_variables.shape[-1] != params.latent_dim:
        shape = tuple(latent_variables.shape)
        msg = (
            f"latent_variables must have final dimension {params.latent_dim}, "
            f"got {shape}."
        )
        raise ValueError(msg)
    if latent_variables.dtype != params.loading.dtype:
        msg = "latent_variables and params must have identical dtypes."
        raise ValueError(msg)
    if latent_variables.device != params.loading.device:
        msg = "latent_variables and params must be on the same device."
        raise ValueError(msg)

    return torch.nn.functional.linear(
        latent_variables,
        params.loading,
        params.offset,
    )


def conditional_distribution(
    latent_variables: torch.Tensor,
    params: GaussianObservationParams,
) -> torch.distributions.Independent:
    """Construct the conditional distribution over observations.

    Parameters
    ----------
    latent_variables : Tensor of float, shape (..., latent_dim)
        Latent-variable values in feature-last form.
    params : GaussianObservationParams
        Concrete Gaussian observation parameters.

    Returns
    -------
    Independent
        Gaussian distribution with batch shape matching the leading dimensions of
        `latent_variables` and event shape `(observation_dim,)`.

    Raises
    ------
    TypeError
        If `latent_variables` is not a floating-point tensor or `params` is not a
        `GaussianObservationParams` instance.
    ValueError
        If the latent-variable dimension, dtype, or device is incompatible with
        `params`.

    Notes
    -----
    Parameter values are assumed to satisfy the constraints documented by
    `GaussianObservationParams`. PyTorch constraint validation is disabled here to
    avoid accelerator synchronization in performance-sensitive paths.
    """
    mean = conditional_mean(latent_variables, params)
    scale = params.noise_precision.rsqrt()
    base_distribution = torch.distributions.Normal(
        loc=mean,
        scale=scale,
        validate_args=False,
    )
    return torch.distributions.Independent(
        base_distribution,
        reinterpreted_batch_ndims=1,
        validate_args=False,
    )
