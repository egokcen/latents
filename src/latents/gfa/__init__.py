"""Group Factor Analysis (GFA)."""

from latents.gfa.checkpoint import GFACAVICheckpoint
from latents.gfa.config import GFAFitConfig
from latents.gfa.model import GFAModel
from latents.gfa.variational import GFAVariationalState

__all__ = [
    "GFACAVICheckpoint",
    "GFAFitConfig",
    "GFAModel",
    "GFAVariationalState",
]
