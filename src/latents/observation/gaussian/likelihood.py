"""Conditional likelihood functions for Gaussian observations."""

import torch

from latents.observation.gaussian.parameters import GaussianObservationParams


def _conditional_scale(
    latent_variables: torch.Tensor,
    params: GaussianObservationParams,
) -> torch.Tensor:
    """Broadcast observation-noise scales across the data dimensions."""
    parameter_batch_shape = params.batch_shape
    parameter_batch_ndim = len(parameter_batch_shape)
    data_batch_ndim = latent_variables.ndim - parameter_batch_ndim - 1
    data_batch_singletons = (1,) * data_batch_ndim

    # Each parameter realization supplies one scale per observation dimension.
    # Singleton dimensions let those scales apply to all associated data samples.
    # scale: (*parameter_batch_shape, observation_dim)
    #     -> (*parameter_batch_shape, *data_batch_singletons, observation_dim)
    return params.noise_precision.rsqrt().reshape(
        *parameter_batch_shape,
        *data_batch_singletons,
        params.observation_dim,
    )


def conditional_mean(
    latent_variables: torch.Tensor,
    params: GaussianObservationParams,
) -> torch.Tensor:
    """Map latent variables to conditional observation means.

    Parameters
    ----------
    latent_variables : Tensor of float
        Latent-variable values in feature-last form, with shape
        `(*parameter_batch_shape, *data_batch_shape, latent_dim)`. The leading
        `parameter_batch_shape` must match `params.batch_shape`. The zero or more
        `data_batch_shape` dimensions index data samples evaluated under each
        parameter realization.
    params : GaussianObservationParams
        Concrete Gaussian observation parameters.

    Returns
    -------
    Tensor
        Conditional observation means with shape
        `(*parameter_batch_shape, *data_batch_shape, observation_dim)`.

    Raises
    ------
    TypeError
        If `latent_variables` is not a floating-point tensor or `params` is not a
        `GaussianObservationParams` instance.
    ValueError
        If the parameter batch shape, latent-variable dimension, dtype, or device
        is incompatible with `params`.

    Notes
    -----
    `parameter_batch_shape` and `data_batch_shape` have distinct roles. For
    example, parameters with `batch_shape=(10,)` and latent variables with shape
    `(10, 100, 5)` describe ten parameter realizations, each evaluated on 100 data
    samples with `latent_dim=5`. Here `parameter_batch_shape=(10,)` and
    `data_batch_shape=(100,)`. The result has shape
    `(10, 100, observation_dim)`.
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
    parameter_batch_shape = params.batch_shape
    parameter_batch_ndim = len(parameter_batch_shape)
    if latent_variables.ndim < parameter_batch_ndim + 1:
        msg = (
            "latent_variables must include the parameter batch dimensions and "
            "a final latent dimension."
        )
        raise ValueError(msg)
    latent_parameter_batch_shape = latent_variables.shape[:parameter_batch_ndim]
    if latent_parameter_batch_shape != parameter_batch_shape:
        msg = (
            "latent_variables must begin with the parameter batch shape "
            f"{tuple(parameter_batch_shape)}, got "
            f"{tuple(latent_parameter_batch_shape)}."
        )
        raise ValueError(msg)
    if latent_variables.dtype != params.loading.dtype:
        msg = "latent_variables and params must have identical dtypes."
        raise ValueError(msg)
    if latent_variables.device != params.loading.device:
        msg = "latent_variables and params must be on the same device."
        raise ValueError(msg)

    # Remove the required parameter-batch prefix and final latent dimension. The
    # remaining dimensions index data samples evaluated under each parameter set.
    data_batch_shape = latent_variables.shape[parameter_batch_ndim:-1]
    data_batch_singletons = (1,) * len(data_batch_shape)

    # Insert one singleton per data axis so the same parameter realization
    # broadcasts across every data sample associated with it.
    # loading: (*parameter_batch_shape, observation_dim, latent_dim)
    #     -> (*parameter_batch_shape, *data_batch_singletons,
    #         observation_dim, latent_dim)
    loading = params.loading.reshape(
        *parameter_batch_shape,
        *data_batch_singletons,
        params.observation_dim,
        params.latent_dim,
    )
    # latent_variables.unsqueeze(-1):
    #     (*parameter_batch_shape, *data_batch_shape, latent_dim, 1)
    # mean: (*parameter_batch_shape, *data_batch_shape, observation_dim)
    mean = torch.matmul(loading, latent_variables.unsqueeze(-1)).squeeze(-1)

    # offset: (*parameter_batch_shape, observation_dim)
    #     -> (*parameter_batch_shape, *data_batch_singletons, observation_dim)
    offset = params.offset.reshape(
        *parameter_batch_shape,
        *data_batch_singletons,
        params.observation_dim,
    )
    return mean + offset


def conditional_distribution(
    latent_variables: torch.Tensor,
    params: GaussianObservationParams,
) -> torch.distributions.Independent:
    """Construct the conditional distribution over observations.

    Parameters
    ----------
    latent_variables : Tensor of float
        Latent-variable values in feature-last form, with shape
        `(*parameter_batch_shape, *data_batch_shape, latent_dim)`. The leading
        `parameter_batch_shape` must match `params.batch_shape`. The zero or more
        `data_batch_shape` dimensions index data samples evaluated under each
        parameter realization.
    params : GaussianObservationParams
        Concrete Gaussian observation parameters.

    Returns
    -------
    Independent
        Gaussian distribution with batch shape
        `(*parameter_batch_shape, *data_batch_shape)`. Its PyTorch event shape is
        `(observation_dim,)`: one event is one complete observed vector, whose
        entries are conditionally independent under this diagonal Gaussian model.

    Raises
    ------
    TypeError
        If `latent_variables` is not a floating-point tensor or `params` is not a
        `GaussianObservationParams` instance.
    ValueError
        If the parameter batch shape, latent-variable dimension, dtype, or device
        is incompatible with `params`.

    Notes
    -----
    `parameter_batch_shape` indexes concrete parameter realizations and equals
    `params.batch_shape`. `data_batch_shape` indexes the data samples evaluated
    under each realization. Both become PyTorch batch dimensions because the
    distribution evaluates them independently. Only the complete observed vector
    is treated as an event.

    Parameter values are assumed to satisfy the constraints documented by
    `GaussianObservationParams`. PyTorch constraint validation is disabled here to
    avoid accelerator synchronization in performance-sensitive paths.
    """
    mean = conditional_mean(latent_variables, params)
    scale = _conditional_scale(latent_variables, params)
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


def sample_observations(
    latent_variables: torch.Tensor,
    params: GaussianObservationParams,
    *,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Draw observations from a conditional Gaussian observation model.

    Parameters
    ----------
    latent_variables : Tensor of float
        Latent-variable values in feature-last form, with shape
        `(*parameter_batch_shape, *data_batch_shape, latent_dim)`. The leading
        `parameter_batch_shape` must match `params.batch_shape`.
    params : GaussianObservationParams
        Concrete Gaussian observation parameters.
    generator : torch.Generator, optional
        Random-number generator used to draw the observation noise. Its device
        must match the parameter device. `None` uses PyTorch's default generator.

    Returns
    -------
    Tensor
        Observation draws with shape
        `(*parameter_batch_shape, *data_batch_shape, observation_dim)`.

    Raises
    ------
    TypeError
        If `latent_variables` is not a floating-point tensor or `params` is not a
        `GaussianObservationParams` instance.
    ValueError
        If the parameter batch shape, latent-variable dimension, dtype, or device
        is incompatible with `params`.

    Notes
    -----
    The draw is reparameterized as a conditional mean plus scaled standard-normal
    noise. Gradient tracking therefore remains connected to `latent_variables` and
    all tensors in `params` when the caller enables autograd.
    """
    mean = conditional_mean(latent_variables, params)
    scale = _conditional_scale(latent_variables, params)
    noise = torch.randn(
        mean.shape,
        dtype=mean.dtype,
        device=mean.device,
        generator=generator,
    )
    return mean + scale * noise
