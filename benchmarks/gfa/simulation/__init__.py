"""Simulation components for GFA benchmark studies."""

from benchmarks.gfa.simulation.conditions import (
    DimensionalityConditionSimulation,
    RecoveryConditionSimulation,
    simulate_dimensionality_grid,
    simulate_recovery_sweep,
)
from benchmarks.gfa.simulation.dataset import SimulatedDataset, sample_dataset
from benchmarks.gfa.simulation.generating_model import (
    GeneratingModel,
    adjust_unitwise_signal_to_noise_ratio,
    generating_shared_variance_fraction,
    sample_generating_model,
)

__all__ = [
    "DimensionalityConditionSimulation",
    "GeneratingModel",
    "RecoveryConditionSimulation",
    "SimulatedDataset",
    "adjust_unitwise_signal_to_noise_ratio",
    "generating_shared_variance_fraction",
    "sample_dataset",
    "sample_generating_model",
    "simulate_dimensionality_grid",
    "simulate_recovery_sweep",
]
