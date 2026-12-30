"""Checkpoint persistence for group factor analysis solvers."""

import os
from dataclasses import dataclass
from typing import Self

import torch

from latents.gfa.fitting.checkpoint._serialization import (
    load_gfa_cavi_checkpoint,
    save_gfa_cavi_checkpoint,
)
from latents.gfa.fitting.solvers.state import GFACAVISolverState
from latents.observation.gaussian import BayesianGaussianObservationPrior


@dataclass(frozen=True, slots=True, eq=False)
class GFACAVICheckpoint:
    """Preserve a group factor analysis fit for seamless continuation.

    Parameters
    ----------
    observation_prior : BayesianGaussianObservationPrior
        Observation-model prior used by the fit.
    solver_state : GFACAVISolverState
        Solver state after initialization or a completed iteration.

    Raises
    ------
    TypeError
        If either component has an incompatible type.

    Notes
    -----
    Keep the training observations separately. To resume an unfinished fit,
    supply them in the original sample and feature order and reuse the saved
    prior. The solver checks the objective and variance bound for consistency.
    These checks cannot establish that the inputs are identical.

    A checkpoint saved after convergence is available for inspection. To fit
    again from that posterior, pass `solver_state.variational_state` as
    `initial` to :meth:`~latents.gfa.GFAModel.fit`.
    """

    observation_prior: BayesianGaussianObservationPrior
    solver_state: GFACAVISolverState

    def __post_init__(self) -> None:
        if not isinstance(self.observation_prior, BayesianGaussianObservationPrior):
            msg = "observation_prior must be a BayesianGaussianObservationPrior."
            raise TypeError(msg)
        if not isinstance(self.solver_state, GFACAVISolverState):
            msg = "solver_state must be a GFACAVISolverState."
            raise TypeError(msg)

    def save(self, path: str | os.PathLike[str]) -> None:
        """Save the checkpoint in SafeTensors format.

        Parameters
        ----------
        path : str or PathLike
            Destination file. The conventional suffix is `.safetensors`.

        Notes
        -----
        Saving atomically replaces an existing destination only after the new
        checkpoint has been written successfully.
        """
        save_gfa_cavi_checkpoint(path, self.observation_prior, self.solver_state)

    @classmethod
    def load(
        cls,
        path: str | os.PathLike[str],
        *,
        device: torch.device | str = "cpu",
    ) -> Self:
        """Load a checkpoint from a SafeTensors file.

        Parameters
        ----------
        path : str or PathLike
            Saved checkpoint file.
        device : torch.device or str, default "cpu"
            Device onto which tensors are loaded.

        Returns
        -------
        GFACAVICheckpoint
            Checkpoint containing the saved prior and solver state.

        Raises
        ------
        ValueError
            If the file schema or checkpoint contents are invalid, or `device`
            cannot be interpreted as a PyTorch device.
        """
        observation_prior, solver_state = load_gfa_cavi_checkpoint(path, device=device)
        return cls(observation_prior=observation_prior, solver_state=solver_state)
