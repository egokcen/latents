"""Inference functions for probabilistic Principal Component Analysis."""

from __future__ import annotations

from latents.data import ObsStatic
from latents.observation import ObsParamsPoint
from latents.ppca.config import PPCAFitConfig
from latents.ppca.tracking import PPCAFitFlags, PPCAFitTracker
from latents.state import LatentsPosteriorStatic

_NOT_IMPLEMENTED_MSG = "PPCA not yet implemented"

# -----------------------------------------------------------------------
# Main fit function
# -----------------------------------------------------------------------


def fit(
    Y: ObsStatic,
    obs_params: ObsParamsPoint,
    latents_posterior: LatentsPosteriorStatic,
    config: PPCAFitConfig | None = None,
    tracker: PPCAFitTracker | None = None,
    flags: PPCAFitFlags | None = None,
    max_iter: int | None = None,
    callbacks: list | None = None,
) -> tuple[ObsParamsPoint, LatentsPosteriorStatic, PPCAFitTracker, PPCAFitFlags]:
    """Fit PPCA by EM on the marginal log likelihood (not yet implemented)."""
    raise NotImplementedError(_NOT_IMPLEMENTED_MSG)


def init_posteriors(
    Y: ObsStatic,
    config: PPCAFitConfig | None = None,
    obs_params: ObsParamsPoint | None = None,
) -> tuple[ObsParamsPoint, LatentsPosteriorStatic]:
    """Initialize params."""
    raise NotImplementedError(_NOT_IMPLEMENTED_MSG)


def infer_latents(
    Y: ObsStatic,
    obs_params: ObsParamsPoint,
    latents_posterior: LatentsPosteriorStatic | None = None,
) -> LatentsPosteriorStatic:
    """Infer the latent posterior given fitted parameters (not yet implemented)."""
    raise NotImplementedError(_NOT_IMPLEMENTED_MSG)
