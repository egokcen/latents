"""Condition-level pairing policies for GFA benchmark simulations."""

from dataclasses import dataclass

import torch

from benchmarks._common.random import RandomStreamRole, torch_generator
from benchmarks.gfa.design import (
    DimensionalityCondition,
    DimensionalityDesign,
    RecoveryCondition,
    RecoveryDesign,
    RecoverySweepName,
    dimensionality_conditions,
    recovery_conditions,
)
from benchmarks.gfa.simulation.dataset import SimulatedDataset, sample_dataset
from benchmarks.gfa.simulation.generating_model import (
    GeneratingModel,
    adjust_unitwise_signal_to_noise_ratio,
    sample_generating_model,
)
from latents.data import GroupLayout
from latents.observation.gaussian import (
    BayesianGaussianObservationPrior,
    BayesianGaussianObservationSample,
    GaussianObservationParams,
    conditional_mean,
)

_BenchmarkCondition = RecoveryCondition | DimensionalityCondition

_RECOVERY_STUDY_ID = 0
_DIMENSIONALITY_STUDY_ID = 1
_RECOVERY_SWEEP_IDS: dict[RecoverySweepName, int] = {
    "n_samples": 0,
    "observation_dim_per_group": 1,
    "generating_latent_dim": 2,
    "n_groups": 3,
    "signal_to_noise_ratio": 4,
}


@dataclass(frozen=True, slots=True, eq=False)
class RecoveryConditionSimulation:
    """Store generating quantities for one recovery-study condition.

    Parameters
    ----------
    condition : RecoveryCondition
        Complete controlled values for this condition.
    generating_model : GeneratingModel
        Prior and concrete parameters used for simulation.
    training : SimulatedDataset
        Dataset used to fit the model.
    held_out : SimulatedDataset
        Independent dataset used to evaluate cross-group prediction.

    Raises
    ------
    TypeError
        If a field has an incompatible type.
    ValueError
        If a dataset or generating model is incompatible with the condition.
    """

    condition: RecoveryCondition
    generating_model: GeneratingModel
    training: SimulatedDataset
    held_out: SimulatedDataset

    def __post_init__(self) -> None:
        if not isinstance(self.condition, RecoveryCondition):
            msg = "condition must be a RecoveryCondition."
            raise TypeError(msg)
        _validate_condition_simulation(
            self.condition,
            self.generating_model,
            self.training,
        )
        if not isinstance(self.held_out, SimulatedDataset):
            msg = "held_out must be a SimulatedDataset."
            raise TypeError(msg)
        _validate_dataset_against_model(self.held_out, self.generating_model)


@dataclass(frozen=True, slots=True, eq=False)
class DimensionalityConditionSimulation:
    """Store generating quantities for one dimensionality-study condition.

    Parameters
    ----------
    condition : DimensionalityCondition
        Complete controlled values for this condition.
    generating_model : GeneratingModel
        Prior and concrete parameters used for simulation.
    training : SimulatedDataset
        Dataset used to fit the overcomplete model.

    Raises
    ------
    TypeError
        If a field has an incompatible type.
    ValueError
        If the dataset or generating model is incompatible with the condition.
    """

    condition: DimensionalityCondition
    generating_model: GeneratingModel
    training: SimulatedDataset

    def __post_init__(self) -> None:
        if not isinstance(self.condition, DimensionalityCondition):
            msg = "condition must be a DimensionalityCondition."
            raise TypeError(msg)
        _validate_condition_simulation(
            self.condition,
            self.generating_model,
            self.training,
        )


def simulate_recovery_sweep(
    design: RecoveryDesign,
    *,
    sweep: RecoverySweepName,
    repetition: int,
    dtype: torch.dtype = torch.float64,
    device: torch.device | str = "cpu",
) -> tuple[RecoveryConditionSimulation, ...]:
    """Simulate one paired repetition of a recovery-study sweep.

    Parameters
    ----------
    design : RecoveryDesign
        Recovery study defining conditions, repetitions, and the base seed.
    sweep : str
        Factor varied across the returned condition simulations.
    repetition : int
        Zero-based independent repetition index.
    dtype : torch.dtype, default torch.float64
        Floating-point data type of the generated quantities.
    device : torch.device or str, default "cpu"
        Device of the generated quantities and random streams.

    Returns
    -------
    tuple of RecoveryConditionSimulation
        Condition simulations in the design's configured sweep order.

    Raises
    ------
    TypeError
        If an argument has an incompatible type.
    ValueError
        If `repetition` lies outside the configured range or `sweep` is not
        supported.

    Notes
    -----
    Sample-count and observation-dimension sweeps use nested subsets of one
    maximum-size simulation. Signal-to-noise ratio conditions share generating
    loadings, latent variables, and standardized noise. Latent-dimension and
    group-count conditions use independent structural realizations.
    """
    if not isinstance(design, RecoveryDesign):
        msg = "design must be a RecoveryDesign."
        raise TypeError(msg)
    _validate_repetition(repetition, design.n_repetitions)
    conditions = recovery_conditions(design, sweep=sweep)
    simulation_device = torch.device(device)
    shared_identifiers = (
        _RECOVERY_STUDY_ID,
        _RECOVERY_SWEEP_IDS[sweep],
        repetition,
    )

    if sweep == "n_samples":
        base_condition = max(conditions, key=lambda condition: condition.n_samples)
        generating_model, training, held_out = _sample_recovery_base(
            base_condition,
            held_out_n_samples=design.held_out_n_samples,
            base_seed=design.base_seed,
            identifiers=shared_identifiers,
            dtype=dtype,
            device=simulation_device,
        )
        return tuple(
            RecoveryConditionSimulation(
                condition=condition,
                generating_model=generating_model,
                training=_subset_dataset_samples(training, condition.n_samples),
                held_out=held_out,
            )
            for condition in conditions
        )

    if sweep == "observation_dim_per_group":
        base_condition = max(
            conditions,
            key=lambda condition: condition.observation_dim_per_group,
        )
        generating_model, training, held_out = _sample_recovery_base(
            base_condition,
            held_out_n_samples=design.held_out_n_samples,
            base_seed=design.base_seed,
            identifiers=shared_identifiers,
            dtype=dtype,
            device=simulation_device,
        )
        return tuple(
            _subset_recovery_observations(
                condition,
                generating_model,
                training,
                held_out,
            )
            for condition in conditions
        )

    if sweep == "signal_to_noise_ratio":
        base_condition = conditions[0]
        generating_model, training, held_out = _sample_recovery_base(
            base_condition,
            held_out_n_samples=design.held_out_n_samples,
            base_seed=design.base_seed,
            identifiers=shared_identifiers,
            dtype=dtype,
            device=simulation_device,
        )
        return tuple(
            _rescale_recovery_simulation(
                condition,
                generating_model,
                training,
                held_out,
            )
            for condition in conditions
        )

    simulations = []
    for condition in conditions:
        structural_value = (
            condition.generating_latent_dim
            if sweep == "generating_latent_dim"
            else condition.n_groups
        )
        identifiers = (*shared_identifiers, structural_value)
        generating_model, training, held_out = _sample_recovery_base(
            condition,
            held_out_n_samples=design.held_out_n_samples,
            base_seed=design.base_seed,
            identifiers=identifiers,
            dtype=dtype,
            device=simulation_device,
        )
        simulations.append(
            RecoveryConditionSimulation(
                condition=condition,
                generating_model=generating_model,
                training=training,
                held_out=held_out,
            )
        )
    return tuple(simulations)


def simulate_dimensionality_grid(
    design: DimensionalityDesign,
    *,
    repetition: int,
    dtype: torch.dtype = torch.float64,
    device: torch.device | str = "cpu",
) -> tuple[DimensionalityConditionSimulation, ...]:
    """Simulate one paired repetition of the dimensionality-study grid.

    Parameters
    ----------
    design : DimensionalityDesign
        Dimensionality study defining conditions, repetitions, and the base seed.
    repetition : int
        Zero-based independent repetition index.
    dtype : torch.dtype, default torch.float64
        Floating-point data type of the generated quantities.
    device : torch.device or str, default "cpu"
        Device of the generated quantities and random streams.

    Returns
    -------
    tuple of DimensionalityConditionSimulation
        Condition simulations ordered first by sample count and then by SNR.

    Raises
    ------
    TypeError
        If an argument has an incompatible type.
    ValueError
        If `repetition` lies outside the configured range.

    Notes
    -----
    Every condition shares one maximum-size latent-variable draw and standardized
    noise draw. Sample-count conditions use leading subsets, while SNR conditions
    rescale the same standardized noise.
    """
    if not isinstance(design, DimensionalityDesign):
        msg = "design must be a DimensionalityDesign."
        raise TypeError(msg)
    _validate_repetition(repetition, design.n_repetitions)
    conditions = dimensionality_conditions(design)
    base_condition = max(conditions, key=lambda condition: condition.n_samples)
    simulation_device = torch.device(device)
    identifiers = (_DIMENSIONALITY_STUDY_ID, repetition)

    generating_model = sample_generating_model(
        base_condition,
        generator=torch_generator(
            design.base_seed,
            role=RandomStreamRole.GENERATING_PARAMETERS,
            identifiers=identifiers,
            device=simulation_device,
        ),
        dtype=dtype,
        device=simulation_device,
    )
    maximum_training = sample_dataset(
        generating_model,
        base_condition.n_samples,
        latent_generator=torch_generator(
            design.base_seed,
            role=RandomStreamRole.TRAINING_LATENTS,
            identifiers=identifiers,
            device=simulation_device,
        ),
        noise_generator=torch_generator(
            design.base_seed,
            role=RandomStreamRole.TRAINING_NOISE,
            identifiers=identifiers,
            device=simulation_device,
        ),
    )

    # Construct each SNR realization once, then reuse it across nested sample
    # counts. The dictionaries preserve object sharing without exposing caches to
    # downstream fitting code.
    models_by_signal_to_noise_ratio: dict[float, GeneratingModel] = {}
    datasets_by_signal_to_noise_ratio: dict[float, SimulatedDataset] = {}
    simulations = []
    for condition in conditions:
        signal_to_noise_ratio = condition.signal_to_noise_ratio
        if signal_to_noise_ratio not in models_by_signal_to_noise_ratio:
            adjusted_model = _adjust_generating_model_signal_to_noise_ratio(
                generating_model,
                signal_to_noise_ratio,
            )
            models_by_signal_to_noise_ratio[signal_to_noise_ratio] = adjusted_model
            datasets_by_signal_to_noise_ratio[signal_to_noise_ratio] = (
                _observations_for_generating_model(maximum_training, adjusted_model)
            )

        adjusted_model = models_by_signal_to_noise_ratio[signal_to_noise_ratio]
        training = _subset_dataset_samples(
            datasets_by_signal_to_noise_ratio[signal_to_noise_ratio],
            condition.n_samples,
        )
        simulations.append(
            DimensionalityConditionSimulation(
                condition=condition,
                generating_model=adjusted_model,
                training=training,
            )
        )
    return tuple(simulations)


def _validate_repetition(repetition: int, n_repetitions: int) -> None:
    """Require an index within a study's configured repetitions."""
    if type(repetition) is not int:
        msg = "repetition must be an integer."
        raise TypeError(msg)
    if repetition < 0 or repetition >= n_repetitions:
        msg = f"repetition must be in [0, {n_repetitions})."
        raise ValueError(msg)


def _validate_condition_simulation(
    condition: _BenchmarkCondition,
    generating_model: GeneratingModel,
    training: SimulatedDataset,
) -> None:
    """Validate the model and training data attached to one condition."""
    if not isinstance(generating_model, GeneratingModel):
        msg = "generating_model must be a GeneratingModel."
        raise TypeError(msg)
    if not isinstance(training, SimulatedDataset):
        msg = "training must be a SimulatedDataset."
        raise TypeError(msg)
    if generating_model.parameters.group_layout.dims != condition.group_dims:
        msg = "generating_model group dimensions must match condition."
        raise ValueError(msg)
    if generating_model.parameters.latent_dim != condition.generating_latent_dim:
        msg = "generating_model latent dimension must match condition."
        raise ValueError(msg)
    if training.observations.shape[0] != condition.n_samples:
        msg = "training sample count must match condition."
        raise ValueError(msg)
    _validate_dataset_against_model(training, generating_model)


def _validate_dataset_against_model(
    dataset: SimulatedDataset,
    generating_model: GeneratingModel,
) -> None:
    """Validate feature dimensions and tensor options against a model."""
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


def _sample_recovery_base(
    condition: RecoveryCondition,
    *,
    held_out_n_samples: int,
    base_seed: int,
    identifiers: tuple[int, ...],
    dtype: torch.dtype,
    device: torch.device,
) -> tuple[GeneratingModel, SimulatedDataset, SimulatedDataset]:
    """Sample one model with independent training and held-out datasets."""
    generating_model = sample_generating_model(
        condition,
        generator=torch_generator(
            base_seed,
            role=RandomStreamRole.GENERATING_PARAMETERS,
            identifiers=identifiers,
            device=device,
        ),
        dtype=dtype,
        device=device,
    )
    training = sample_dataset(
        generating_model,
        condition.n_samples,
        latent_generator=torch_generator(
            base_seed,
            role=RandomStreamRole.TRAINING_LATENTS,
            identifiers=identifiers,
            device=device,
        ),
        noise_generator=torch_generator(
            base_seed,
            role=RandomStreamRole.TRAINING_NOISE,
            identifiers=identifiers,
            device=device,
        ),
    )
    held_out = sample_dataset(
        generating_model,
        held_out_n_samples,
        latent_generator=torch_generator(
            base_seed,
            role=RandomStreamRole.HELD_OUT_LATENTS,
            identifiers=identifiers,
            device=device,
        ),
        noise_generator=torch_generator(
            base_seed,
            role=RandomStreamRole.HELD_OUT_NOISE,
            identifiers=identifiers,
            device=device,
        ),
    )
    return generating_model, training, held_out


def _subset_dataset_samples(
    dataset: SimulatedDataset,
    n_samples: int,
) -> SimulatedDataset:
    """Return the leading samples of one maximum-size simulation."""
    if n_samples == dataset.observations.shape[0]:
        return dataset
    return SimulatedDataset(
        latent_variables=dataset.latent_variables[:n_samples],
        standardized_noise=dataset.standardized_noise[:n_samples],
        observations=dataset.observations[:n_samples],
    )


def _observation_indices(
    source_group_layout: GroupLayout,
    target_group_layout: GroupLayout,
    *,
    device: torch.device,
) -> torch.Tensor:
    """Select the leading observation units within every source group."""
    if source_group_layout.n_groups != target_group_layout.n_groups:
        msg = "Source and target layouts must contain the same number of groups."
        raise ValueError(msg)
    if any(
        target_dim > source_dim
        for source_dim, target_dim in zip(
            source_group_layout.dims,
            target_group_layout.dims,
            strict=True,
        )
    ):
        msg = "Target group dimensions must not exceed source group dimensions."
        raise ValueError(msg)

    # Group blocks are contiguous, but retaining each group's leading units is not
    # one contiguous slice across the complete observation axis.
    return torch.cat(
        tuple(
            torch.arange(
                group_slice.start,
                group_slice.start + target_dim,
                device=device,
            )
            for group_slice, target_dim in zip(
                source_group_layout.slices,
                target_group_layout.dims,
                strict=True,
            )
        )
    )


def _subset_generating_model_observations(
    generating_model: GeneratingModel,
    target_group_layout: GroupLayout,
) -> GeneratingModel:
    """Retain the leading observation units within every group."""
    source_group_layout = generating_model.parameters.group_layout
    if source_group_layout == target_group_layout:
        return generating_model
    params = generating_model.parameters.params
    indices = _observation_indices(
        source_group_layout,
        target_group_layout,
        device=params.loading.device,
    )
    prior = generating_model.prior
    subset_prior = BayesianGaussianObservationPrior(
        group_layout=target_group_layout,
        ard_shape=prior.ard_shape,
        ard_rate=prior.ard_rate,
        offset_precision=prior.offset_precision.index_select(-1, indices),
        noise_precision_shape=prior.noise_precision_shape.index_select(-1, indices),
        noise_precision_rate=prior.noise_precision_rate.index_select(-1, indices),
        loading_mask=prior.loading_mask,
    )
    subset_parameters = BayesianGaussianObservationSample(
        group_layout=target_group_layout,
        params=GaussianObservationParams(
            loading=params.loading.index_select(-2, indices),
            offset=params.offset.index_select(-1, indices),
            noise_precision=params.noise_precision.index_select(-1, indices),
        ),
        ard=generating_model.parameters.ard,
        loading_mask=generating_model.parameters.loading_mask,
    )
    return GeneratingModel(prior=subset_prior, parameters=subset_parameters)


def _subset_dataset_observations(
    dataset: SimulatedDataset,
    source_group_layout: GroupLayout,
    target_group_layout: GroupLayout,
) -> SimulatedDataset:
    """Retain the leading observation units within every group."""
    if source_group_layout == target_group_layout:
        return dataset
    indices = _observation_indices(
        source_group_layout,
        target_group_layout,
        device=dataset.observations.device,
    )
    return SimulatedDataset(
        latent_variables=dataset.latent_variables,
        standardized_noise=dataset.standardized_noise.index_select(-1, indices),
        observations=dataset.observations.index_select(-1, indices),
    )


def _subset_recovery_observations(
    condition: RecoveryCondition,
    generating_model: GeneratingModel,
    training: SimulatedDataset,
    held_out: SimulatedDataset,
) -> RecoveryConditionSimulation:
    """Construct one observation-dimension condition from a larger draw."""
    source_group_layout = generating_model.parameters.group_layout
    target_group_layout = GroupLayout(condition.group_dims)
    subset_model = _subset_generating_model_observations(
        generating_model,
        target_group_layout,
    )
    return RecoveryConditionSimulation(
        condition=condition,
        generating_model=subset_model,
        training=_subset_dataset_observations(
            training,
            source_group_layout,
            target_group_layout,
        ),
        held_out=_subset_dataset_observations(
            held_out,
            source_group_layout,
            target_group_layout,
        ),
    )


def _adjust_generating_model_signal_to_noise_ratio(
    generating_model: GeneratingModel,
    target_signal_to_noise_ratio: float,
) -> GeneratingModel:
    """Return a model with adjusted unitwise noise precisions."""
    return GeneratingModel(
        prior=generating_model.prior,
        parameters=adjust_unitwise_signal_to_noise_ratio(
            generating_model.parameters,
            target_signal_to_noise_ratio,
        ),
    )


def _observations_for_generating_model(
    dataset: SimulatedDataset,
    generating_model: GeneratingModel,
) -> SimulatedDataset:
    """Recompute observations from retained latent and noise draws."""
    params = generating_model.parameters.params
    observations = conditional_mean(dataset.latent_variables, params) + (
        dataset.standardized_noise * params.noise_precision.rsqrt()
    )
    return SimulatedDataset(
        latent_variables=dataset.latent_variables,
        standardized_noise=dataset.standardized_noise,
        observations=observations,
    )


def _rescale_recovery_simulation(
    condition: RecoveryCondition,
    generating_model: GeneratingModel,
    training: SimulatedDataset,
    held_out: SimulatedDataset,
) -> RecoveryConditionSimulation:
    """Construct one SNR condition from shared standardized random draws."""
    adjusted_model = _adjust_generating_model_signal_to_noise_ratio(
        generating_model,
        condition.signal_to_noise_ratio,
    )
    return RecoveryConditionSimulation(
        condition=condition,
        generating_model=adjusted_model,
        training=_observations_for_generating_model(training, adjusted_model),
        held_out=_observations_for_generating_model(held_out, adjusted_model),
    )
