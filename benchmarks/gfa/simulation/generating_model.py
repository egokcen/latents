"""Generating models for GFA benchmark simulations."""

import math
from dataclasses import dataclass

import torch

from latents.data import GroupLayout
from latents.observation.gaussian import (
    BayesianGaussianObservationPrior,
    BayesianGaussianObservationSample,
    GaussianObservationParams,
)

# A concentrated Gamma prior keeps the typical loading scale comparable across
# conditions without making every simulated parameter realization identical.
_ARD_SHAPE = 100.0
_ARD_RATE = 100.0
_OFFSET_PRECISION = 1.0
# These values complete the prior. Each study sets its noise level after drawing
# the generating parameters.
_NOISE_PRECISION_SHAPE = 1.0
_NOISE_PRECISION_RATE = 1.0


@dataclass(frozen=True, slots=True, eq=False)
class GeneratingModel:
    """Store the prior and one parameter draw used to simulate benchmark data.

    Parameters
    ----------
    prior : BayesianGaussianObservationPrior
        Prior from which the concrete observation parameters were drawn.
    parameters : BayesianGaussianObservationSample
        One concrete parameter realization. Its noise precisions may be adjusted
        after sampling to satisfy the benchmark's target signal-to-noise ratio
        (SNR).

    Raises
    ------
    TypeError
        If either field has an incompatible type.
    ValueError
        If the prior and sampled parameters have incompatible dimensions, data
        types, devices, or loading masks, or if the parameters contain batch
        dimensions.
    """

    prior: BayesianGaussianObservationPrior
    parameters: BayesianGaussianObservationSample

    def __post_init__(self) -> None:
        if not isinstance(self.prior, BayesianGaussianObservationPrior):
            msg = "prior must be a BayesianGaussianObservationPrior."
            raise TypeError(msg)
        if not isinstance(self.parameters, BayesianGaussianObservationSample):
            msg = "parameters must be a BayesianGaussianObservationSample."
            raise TypeError(msg)
        if self.parameters.batch_shape:
            msg = "parameters must represent one parameter realization."
            raise ValueError(msg)
        if self.parameters.group_layout != self.prior.group_layout:
            msg = "prior and parameters must have the same group layout."
            raise ValueError(msg)
        if self.parameters.latent_dim != self.prior.latent_dim:
            msg = "prior and parameters must have the same latent dimension."
            raise ValueError(msg)
        if self.parameters.params.loading.dtype != self.prior.ard_shape.dtype:
            msg = "prior and parameters must have the same dtype."
            raise ValueError(msg)
        if self.parameters.params.loading.device != self.prior.ard_shape.device:
            msg = "prior and parameters must be on the same device."
            raise ValueError(msg)
        if not torch.equal(self.parameters.loading_mask, self.prior.loading_mask):
            msg = "prior and parameters must have the same loading mask."
            raise ValueError(msg)


def adjust_unitwise_signal_to_noise_ratio(
    sample: BayesianGaussianObservationSample,
    target_signal_to_noise_ratio: float,
) -> BayesianGaussianObservationSample:
    r"""Set every observation unit to the same target SNR.

    Parameters
    ----------
    sample : BayesianGaussianObservationSample
        One concrete observation-parameter realization.
    target_signal_to_noise_ratio : float
        Positive finite target SNR for each observation unit.

    Returns
    -------
    BayesianGaussianObservationSample
        Parameters with adjusted noise precisions. Loadings, offsets, automatic
        relevance determination values, and the loading mask are unchanged.

    Raises
    ------
    TypeError
        If `sample` or `target_signal_to_noise_ratio` has an incompatible type.
    ValueError
        If the target is not positive and finite, the sample contains batch
        dimensions, or an observation unit has zero loading energy.

    Notes
    -----
    The signal variance of unit :math:`i` under standard-normal latent variables
    is :math:`\sum_j C_{ij}^2`. Its noise variance is the reciprocal of its noise
    precision. Setting the precision to the target SNR divided by signal variance
    therefore gives every unit the requested ratio.
    """
    if not isinstance(sample, BayesianGaussianObservationSample):
        msg = "sample must be a BayesianGaussianObservationSample."
        raise TypeError(msg)
    if type(target_signal_to_noise_ratio) is not float:
        msg = "target_signal_to_noise_ratio must be a float."
        raise TypeError(msg)
    if (
        not math.isfinite(target_signal_to_noise_ratio)
        or target_signal_to_noise_ratio <= 0
    ):
        msg = "target_signal_to_noise_ratio must be positive and finite."
        raise ValueError(msg)
    if sample.batch_shape:
        msg = "sample must represent one parameter realization."
        raise ValueError(msg)

    signal_variance = sample.params.loading.square().sum(dim=-1)
    if torch.any(signal_variance == 0).item():
        msg = "Every observation unit must have positive loading energy."
        raise ValueError(msg)

    noise_precision = target_signal_to_noise_ratio / signal_variance
    return BayesianGaussianObservationSample(
        group_layout=sample.group_layout,
        params=GaussianObservationParams(
            loading=sample.params.loading,
            offset=sample.params.offset,
            noise_precision=noise_precision,
        ),
        ard=sample.ard,
        loading_mask=sample.loading_mask,
    )


def adjust_generating_model_signal_to_noise_ratio(
    generating_model: GeneratingModel,
    target_signal_to_noise_ratio: float,
) -> GeneratingModel:
    """Set a generating model's signal-to-noise ratio per observation unit.

    Parameters
    ----------
    generating_model : GeneratingModel
        Model containing the prior and one observation-parameter draw.
    target_signal_to_noise_ratio : float
        Positive finite ratio to apply to every observation unit.

    Returns
    -------
    GeneratingModel
        Model with the original prior and parameter draw with rescaled noise
        precisions.

    Raises
    ------
    TypeError
        If `target_signal_to_noise_ratio` has a type other than `float`.
    ValueError
        If the target ratio is nonpositive or non-finite, or an observation
        unit has zero loading energy.
    """
    return GeneratingModel(
        prior=generating_model.prior,
        parameters=adjust_unitwise_signal_to_noise_ratio(
            generating_model.parameters,
            target_signal_to_noise_ratio,
        ),
    )


def make_generating_prior(
    group_layout: GroupLayout,
    latent_dim: int,
    *,
    dtype: torch.dtype = torch.float64,
    device: torch.device | str = "cpu",
) -> BayesianGaussianObservationPrior:
    """Construct the dense generating prior shared by the benchmark studies.

    Parameters
    ----------
    group_layout : GroupLayout
        Observation groups for the generating model.
    latent_dim : int
        Number of generating latent dimensions.
    dtype : torch.dtype, default torch.float64
        Data type of the prior hyperparameters.
    device : torch.device or str, default "cpu"
        Device of the prior hyperparameters.

    Returns
    -------
    BayesianGaussianObservationPrior
        Homogeneous prior with all loadings active.
    """
    return BayesianGaussianObservationPrior.homogeneous(
        group_layout,
        latent_dim,
        ard_shape=_ARD_SHAPE,
        ard_rate=_ARD_RATE,
        offset_precision=_OFFSET_PRECISION,
        noise_precision_shape=_NOISE_PRECISION_SHAPE,
        noise_precision_rate=_NOISE_PRECISION_RATE,
        dtype=dtype,
        device=device,
    )


def sample_generating_model(
    group_layout: GroupLayout,
    generating_latent_dim: int,
    *,
    signal_to_noise_ratio: float,
    generator: torch.Generator,
    dtype: torch.dtype = torch.float64,
    device: torch.device | str = "cpu",
) -> GeneratingModel:
    """Sample benchmark parameters and set each feature's signal-to-noise ratio.

    Parameters
    ----------
    group_layout : GroupLayout
        Observation groups for the generating model.
    generating_latent_dim : int
        Number of generating latent dimensions.
    signal_to_noise_ratio : float
        Positive finite target signal-to-noise ratio for each observation feature.
    generator : torch.Generator
        Random-number generator used for the parameter draw. Its device must
        match `device`.
    dtype : torch.dtype, default torch.float64
        Floating-point data type of the generated model.
    device : torch.device or str, default "cpu"
        Device of the generated model.

    Returns
    -------
    GeneratingModel
        Prior and one adjusted parameter realization.

    Raises
    ------
    TypeError
        If an argument has an incompatible type.
    ValueError
        If a dimension or target signal-to-noise ratio is invalid, or a feature
        has no loading energy.
    """
    if not isinstance(generator, torch.Generator):
        msg = "generator must be a torch.Generator."
        raise TypeError(msg)

    prior = make_generating_prior(
        group_layout,
        generating_latent_dim,
        dtype=dtype,
        device=device,
    )
    sampled_parameters = prior.sample(generator=generator)
    parameters = adjust_unitwise_signal_to_noise_ratio(
        sampled_parameters,
        signal_to_noise_ratio,
    )
    return GeneratingModel(prior=prior, parameters=parameters)


def generating_shared_variance_fraction(
    generating_model: GeneratingModel,
) -> torch.Tensor:
    """Compute each latent variable's shared-variance fraction by group.

    Parameters
    ----------
    generating_model : GeneratingModel
        Concrete generating parameters to summarize.

    Returns
    -------
    Tensor of float, shape (n_groups, latent_dim)
        Within-group loading-column energies normalized to sum to one.

    Raises
    ------
    TypeError
        If `generating_model` has an incompatible type.
    """
    if not isinstance(generating_model, GeneratingModel):
        msg = "generating_model must be a GeneratingModel."
        raise TypeError(msg)

    loading = generating_model.parameters.params.loading
    loading_by_group = torch.split(
        loading,
        generating_model.parameters.group_layout.dims,
        dim=-2,
    )
    loading_energy = torch.stack(
        tuple(group_loading.square().sum(dim=-2) for group_loading in loading_by_group)
    )
    return loading_energy / loading_energy.sum(dim=-1, keepdim=True)
