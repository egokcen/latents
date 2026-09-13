"""Solvers for Group Factor Analysis."""

from latents.gfa.solvers.cavi import CAVI
from latents.gfa.solvers.state import GFACAVIConfiguration, GFACAVISolverState

__all__ = ["CAVI", "GFACAVIConfiguration", "GFACAVISolverState"]
