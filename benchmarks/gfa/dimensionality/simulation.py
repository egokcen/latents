"""Paired simulations for the group factor analysis dimensionality study."""

from dataclasses import dataclass

import torch

from benchmarks._common.design import validate_repetition
from benchmarks._common.random import RandomStreamRole, torch_generator
from benchmarks.gfa.dimensionality.design import (
    DimensionalityCondition,
    DimensionalityDesign,
    dimensionality_conditions,
)
from benchmarks.gfa.simulation.dataset import (
    SimulatedDataset,
    rebuild_dataset_observations,
    sample_dataset,
    subset_dataset_samples,
    validate_training_dataset,
)
from benchmarks.gfa.simulation.generating_model import (
    GeneratingModel,
    adjust_generating_model_signal_to_noise_ratio,
    generating_shared_variance_fraction,
    sample_generating_model,
)
from latents.data import GroupLayout

_DIMENSIONALITY_STUDY_ID = 1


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
        validate_training_dataset(
            self.generating_model,
            self.training,
            group_dims=self.condition.group_dims,
            generating_latent_dim=self.condition.generating_latent_dim,
            n_samples=self.condition.n_samples,
        )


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
        Condition simulations ordered first by sample count and then by
        signal-to-noise ratio (SNR).

    Raises
    ------
    TypeError
        If an argument has an incompatible type.
    ValueError
        If `repetition` lies outside the configured range or a generating latent
        variable falls below the study's shared-variance threshold.

    Notes
    -----
    Every condition shares one maximum-size latent-variable draw and standardized
    noise draw. Sample-count conditions use leading subsets, while SNR conditions
    rescale the same standardized noise.
    """
    if not isinstance(design, DimensionalityDesign):
        msg = "design must be a DimensionalityDesign."
        raise TypeError(msg)
    validate_repetition(repetition, design.n_repetitions)
    conditions = dimensionality_conditions(design)
    base_condition = max(conditions, key=lambda condition: condition.n_samples)
    simulation_device = torch.device(device)
    identifiers = (_DIMENSIONALITY_STUDY_ID, repetition)

    generating_model = sample_generating_model(
        GroupLayout(base_condition.group_dims),
        base_condition.generating_latent_dim,
        signal_to_noise_ratio=base_condition.signal_to_noise_ratio,
        generator=torch_generator(
            design.base_seed,
            role=RandomStreamRole.GENERATING_PARAMETERS,
            identifiers=identifiers,
            device=simulation_device,
        ),
        dtype=dtype,
        device=simulation_device,
    )
    # Every condition shares the same loadings, so validate the generating draw once.
    minimum_fraction = (
        generating_shared_variance_fraction(generating_model).min().item()
    )
    if minimum_fraction < design.shared_variance_threshold:
        msg = (
            f"In dimensionality repetition {repetition}, a generating latent variable "
            f"explains {minimum_fraction:.6g} of the shared variance, below the "
            f"configured fraction of {design.shared_variance_threshold:.6g}."
        )
        raise ValueError(msg)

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
            adjusted_model = adjust_generating_model_signal_to_noise_ratio(
                generating_model,
                signal_to_noise_ratio,
            )
            models_by_signal_to_noise_ratio[signal_to_noise_ratio] = adjusted_model
            datasets_by_signal_to_noise_ratio[signal_to_noise_ratio] = (
                rebuild_dataset_observations(maximum_training, adjusted_model)
            )

        adjusted_model = models_by_signal_to_noise_ratio[signal_to_noise_ratio]
        training = subset_dataset_samples(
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
