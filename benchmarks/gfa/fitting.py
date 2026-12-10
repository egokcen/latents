"""Model fitting for individual GFA benchmark conditions."""

from dataclasses import dataclass

import torch

from benchmarks.gfa.dimensionality.simulation import DimensionalityConditionSimulation
from benchmarks.gfa.recovery.simulation import RecoveryConditionSimulation
from latents.gfa import GFAModel
from latents.gfa.fitting.result import GFAFitResult
from latents.gfa.fitting.solvers import CAVI

_ConditionSimulation = RecoveryConditionSimulation | DimensionalityConditionSimulation


@dataclass(frozen=True, slots=True, eq=False)
class GFAConditionFit:
    """Store one simulation together with its fitted GFA model and result.

    Parameters
    ----------
    simulation : RecoveryConditionSimulation or DimensionalityConditionSimulation
        Generating model, training data, and controlled condition values.
    model : GFAModel
        Model fitted to the simulation's training observations.
    result : GFAFitResult
        Training-data latent posterior and solver diagnostics.

    Raises
    ------
    TypeError
        If a field has an incompatible type.
    ValueError
        If the model is unfitted or its group layout, latent dimension, data
        type, device, or training posterior is incompatible with the simulation.
    """

    simulation: _ConditionSimulation
    model: GFAModel
    result: GFAFitResult

    def __post_init__(self) -> None:
        if not isinstance(
            self.simulation,
            (RecoveryConditionSimulation, DimensionalityConditionSimulation),
        ):
            msg = "simulation must be a recovery or dimensionality simulation."
            raise TypeError(msg)
        if not isinstance(self.model, GFAModel):
            msg = "model must be a GFAModel."
            raise TypeError(msg)
        if not isinstance(self.result, GFAFitResult):
            msg = "result must be a GFAFitResult."
            raise TypeError(msg)
        if not self.model.is_fitted:
            msg = "model must be fitted."
            raise ValueError(msg)

        condition = self.simulation.condition
        expected_latent_dim = _fitted_latent_dim(self.simulation)
        if self.model.group_layout.dims != condition.group_dims:
            msg = "model group dimensions must match simulation."
            raise ValueError(msg)
        if self.model.latent_dim != expected_latent_dim:
            msg = "model latent dimension must match the fitted condition."
            raise ValueError(msg)

        observations = self.simulation.training.observations
        if self.model.dtype != observations.dtype:
            msg = "model and training observations must have the same dtype."
            raise ValueError(msg)
        if self.model.device != observations.device:
            msg = "model and training observations must be on the same device."
            raise ValueError(msg)
        expected_posterior_shape = (condition.n_samples, expected_latent_dim)
        if self.result.training_posterior.mean.shape != expected_posterior_shape:
            msg = "training posterior shape must match the fitted condition."
            raise ValueError(msg)


def fit_condition(
    simulation: _ConditionSimulation,
    *,
    solver: CAVI,
    generator: torch.Generator,
) -> GFAConditionFit:
    """Fit GFA to one simulated benchmark condition.

    Parameters
    ----------
    simulation : RecoveryConditionSimulation or DimensionalityConditionSimulation
        Condition simulation containing the training observations.
    solver : CAVI
        Coordinate ascent variational inference solver. Benchmark callers supply
        it explicitly so its numerical policy can be recorded with the study.
    generator : torch.Generator
        Random-number generator used only for variational initialization. Its
        device must match the simulation tensors.

    Returns
    -------
    GFAConditionFit
        Simulation, fitted model, and fit result.

    Raises
    ------
    TypeError
        If an argument has an incompatible type.

    Notes
    -----
    Recovery fits use the generating latent dimensionality. Dimensionality-study
    fits use the deliberately overcomplete dimensionality stored in their
    condition. The fitted model uses Latents' default weakly informative prior;
    the generating prior remains part of the simulation ground truth.
    """
    if not isinstance(
        simulation,
        (RecoveryConditionSimulation, DimensionalityConditionSimulation),
    ):
        msg = "simulation must be a recovery or dimensionality simulation."
        raise TypeError(msg)
    if not isinstance(solver, CAVI):
        msg = "solver must be a CAVI object."
        raise TypeError(msg)
    if not isinstance(generator, torch.Generator):
        msg = "generator must be a torch.Generator."
        raise TypeError(msg)

    observations = simulation.training.observations
    model = GFAModel(
        group_layout=simulation.condition.group_dims,
        latent_dim=_fitted_latent_dim(simulation),
        dtype=observations.dtype,
        device=observations.device,
    )
    result = model.fit(
        observations,
        solver=solver,
        generator=generator,
    )
    return GFAConditionFit(
        simulation=simulation,
        model=model,
        result=result,
    )


def _fitted_latent_dim(simulation: _ConditionSimulation) -> int:
    """Return the latent dimensionality fitted in one study condition."""
    if isinstance(simulation, RecoveryConditionSimulation):
        return simulation.condition.generating_latent_dim
    return simulation.condition.fitted_latent_dim
