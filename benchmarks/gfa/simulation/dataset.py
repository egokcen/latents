"""Dataset draws for GFA benchmark simulations."""

from dataclasses import dataclass

import torch

from benchmarks.gfa.simulation.generating_model import GeneratingModel
from latents.observation.gaussian import conditional_mean
from latents.state import StaticLatentPrior


@dataclass(frozen=True, slots=True, eq=False)
class SimulatedDataset:
    """Store random quantities and observations for one simulated dataset.

    Parameters
    ----------
    latent_variables : Tensor of float, shape (n_samples, latent_dim)
        Standard-normal latent-variable draws.
    standardized_noise : Tensor of float, shape (n_samples, observation_dim)
        Standard-normal noise before scaling by observation standard deviations.
    observations : Tensor of float, shape (n_samples, observation_dim)
        Simulated observations.

    Raises
    ------
    TypeError
        If a field is not a floating-point tensor.
    ValueError
        If the tensors do not describe one feature-last dataset with compatible
        sample counts, data types, and devices.
    """

    latent_variables: torch.Tensor
    standardized_noise: torch.Tensor
    observations: torch.Tensor

    def __post_init__(self) -> None:
        tensors = (
            ("latent_variables", self.latent_variables),
            ("standardized_noise", self.standardized_noise),
            ("observations", self.observations),
        )
        for name, tensor in tensors:
            if not isinstance(tensor, torch.Tensor):
                msg = f"{name} must be a torch.Tensor."
                raise TypeError(msg)
            if not torch.is_floating_point(tensor):
                msg = f"{name} must be a floating-point tensor."
                raise TypeError(msg)
            if tensor.ndim != 2:
                msg = f"{name} must be a matrix."
                raise ValueError(msg)
            if 0 in tensor.shape:
                msg = f"{name} dimensions must be positive."
                raise ValueError(msg)

        if self.standardized_noise.shape != self.observations.shape:
            msg = "standardized_noise and observations must have identical shapes."
            raise ValueError(msg)
        if self.latent_variables.shape[0] != self.observations.shape[0]:
            msg = "All tensors must have the same number of samples."
            raise ValueError(msg)
        for name, tensor in tensors[1:]:
            if tensor.dtype != self.latent_variables.dtype:
                msg = f"{name} and latent_variables must have the same dtype."
                raise ValueError(msg)
            if tensor.device != self.latent_variables.device:
                msg = f"{name} and latent_variables must be on the same device."
                raise ValueError(msg)


def sample_dataset(
    generating_model: GeneratingModel,
    n_samples: int,
    *,
    latent_generator: torch.Generator,
    noise_generator: torch.Generator,
) -> SimulatedDataset:
    """Sample one dataset from a benchmark generating model.

    Parameters
    ----------
    generating_model : GeneratingModel
        Prior and concrete observation parameters defining the model.
    n_samples : int
        Number of independent data samples to generate.
    latent_generator : torch.Generator
        Random-number generator used only for latent variables.
    noise_generator : torch.Generator
        Random-number generator used only for standardized observation noise.

    Returns
    -------
    SimulatedDataset
        Latent variables, standardized noise, and observations. Separate random
        generators let benchmark studies share either random quantity across
        selected conditions without coupling the other.

    Raises
    ------
    TypeError
        If an argument has an incompatible type.
    ValueError
        If `n_samples` is not positive.
    """
    if not isinstance(generating_model, GeneratingModel):
        msg = "generating_model must be a GeneratingModel."
        raise TypeError(msg)
    if type(n_samples) is not int:
        msg = "n_samples must be an integer."
        raise TypeError(msg)
    if n_samples <= 0:
        msg = "n_samples must be positive."
        raise ValueError(msg)
    for name, generator in (
        ("latent_generator", latent_generator),
        ("noise_generator", noise_generator),
    ):
        if not isinstance(generator, torch.Generator):
            msg = f"{name} must be a torch.Generator."
            raise TypeError(msg)

    params = generating_model.parameters.params
    latent_variables = StaticLatentPrior().sample(
        n_samples,
        params.latent_dim,
        generator=latent_generator,
        dtype=params.loading.dtype,
        device=params.loading.device,
    )
    standardized_noise = torch.randn(
        n_samples,
        params.observation_dim,
        generator=noise_generator,
        dtype=params.loading.dtype,
        device=params.loading.device,
    )
    # standardized_noise: (n_samples, observation_dim); the unitwise standard
    # deviations broadcast across samples.
    observations = conditional_mean(latent_variables, params) + (
        standardized_noise * params.noise_precision.rsqrt()
    )
    return SimulatedDataset(
        latent_variables=latent_variables,
        standardized_noise=standardized_noise,
        observations=observations,
    )


def subset_dataset_samples(
    dataset: SimulatedDataset,
    n_samples: int,
) -> SimulatedDataset:
    """Return the leading samples of one maximum-size simulation.

    Parameters
    ----------
    dataset : SimulatedDataset
        Dataset containing the full sequence of simulated samples.
    n_samples : int
        Number of leading samples to retain. Must be positive and at most the
        number of samples in `dataset`.

    Returns
    -------
    SimulatedDataset
        Dataset whose tensors are leading views of the input tensors, or the
        original dataset when retaining every sample.
    """
    if n_samples == dataset.observations.shape[0]:
        return dataset
    return SimulatedDataset(
        latent_variables=dataset.latent_variables[:n_samples],
        standardized_noise=dataset.standardized_noise[:n_samples],
        observations=dataset.observations[:n_samples],
    )


def rebuild_dataset_observations(
    dataset: SimulatedDataset,
    generating_model: GeneratingModel,
) -> SimulatedDataset:
    """Recompute observations from retained latent and noise draws.

    Parameters
    ----------
    dataset : SimulatedDataset
        Source of the latent-variable and standardized-noise draws.
    generating_model : GeneratingModel
        Model whose parameters determine the new observations. Its latent and
        observation dimensions, data type, and device must match `dataset`.

    Returns
    -------
    SimulatedDataset
        The original latent variables and standardized noise with newly
        computed observations. The new observation tensor has the same shape
        as `dataset.observations`.
    """
    params = generating_model.parameters.params
    observations = conditional_mean(dataset.latent_variables, params) + (
        dataset.standardized_noise * params.noise_precision.rsqrt()
    )
    return SimulatedDataset(
        latent_variables=dataset.latent_variables,
        standardized_noise=dataset.standardized_noise,
        observations=observations,
    )


def validate_training_dataset(
    generating_model: GeneratingModel,
    training: SimulatedDataset,
    *,
    group_dims: tuple[int, ...],
    generating_latent_dim: int,
    n_samples: int,
) -> None:
    """Validate the model and training data attached to one condition.

    Parameters
    ----------
    generating_model : GeneratingModel
        Model used to generate the training dataset.
    training : SimulatedDataset
        Training dataset to check against the model and condition.
    group_dims : tuple of int
        Observation dimension of each group in the condition.
    generating_latent_dim : int
        Number of latent variables specified by the condition.
    n_samples : int
        Number of training samples specified by the condition.

    Raises
    ------
    TypeError
        If `generating_model` or `training` has an incompatible type.
    ValueError
        If the model disagrees with the condition's group or latent dimensions,
        the training sample count differs from `n_samples`, or the dataset and
        model differ in feature dimensions, data type, or device.
    """
    if not isinstance(generating_model, GeneratingModel):
        msg = "generating_model must be a GeneratingModel."
        raise TypeError(msg)
    if not isinstance(training, SimulatedDataset):
        msg = "training must be a SimulatedDataset."
        raise TypeError(msg)
    if generating_model.parameters.group_layout.dims != group_dims:
        msg = "generating_model group dimensions must match condition."
        raise ValueError(msg)
    if generating_model.parameters.latent_dim != generating_latent_dim:
        msg = "generating_model latent dimension must match condition."
        raise ValueError(msg)
    if training.observations.shape[0] != n_samples:
        msg = "training sample count must match condition."
        raise ValueError(msg)
    validate_dataset_against_model(training, generating_model)


def validate_dataset_against_model(
    dataset: SimulatedDataset,
    generating_model: GeneratingModel,
) -> None:
    """Check that a simulated dataset is compatible with a generating model.

    Parameters
    ----------
    dataset : SimulatedDataset
        Validated dataset with latent variables and observations to check.
    generating_model : GeneratingModel
        Validated model with the expected feature dimensions, data type, and
        device.

    Raises
    ------
    ValueError
        If the latent dimension, observation dimension, data type, or device
        differs between the dataset and model.
    """
    params = generating_model.parameters.params
    if dataset.latent_variables.shape[-1] != params.latent_dim:
        msg = "dataset latent dimension must match generating_model."
        raise ValueError(msg)
    if dataset.observations.shape[-1] != params.observation_dim:
        msg = "dataset observation dimension must match generating_model."
        raise ValueError(msg)
    if dataset.observations.dtype != params.loading.dtype:
        msg = "dataset and generating_model must have the same dtype."
        raise ValueError(msg)
    if dataset.observations.device != params.loading.device:
        msg = "dataset and generating_model must be on the same device."
        raise ValueError(msg)
