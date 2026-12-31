"""Solvers for group factor analysis."""

from latents.gfa.fitting.solvers.cavi import CAVI
from latents.gfa.fitting.solvers.state import (
    GFACAVIConfiguration,
    GFACAVISolverState,
)

__all__ = ["CAVI", "GFACAVIConfiguration", "GFACAVISolverState"]
