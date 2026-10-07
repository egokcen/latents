"""Group Factor Analysis (GFA)."""

from latents.gfa.config import GFAFitConfig
from latents.gfa.fitting.variational import GFAVariationalState
from latents.gfa.model import GFAModel

__all__ = [
    "GFAFitConfig",
    "GFAModel",
    "GFAVariationalState",
]
