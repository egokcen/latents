"""Group Factor Analysis (GFA)."""

from latents.gfa.config import GFAFitConfig
from latents.gfa.model import GFAModel
from latents.gfa.variational import GFAVariationalState

__all__ = [
    "GFAFitConfig",
    "GFAModel",
    "GFAVariationalState",
]
