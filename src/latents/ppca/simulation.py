"""Simulate data from the probabilistic PCA generative model."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass

import numpy as np
from safetensors import safe_open

from latents._internal.serialization import save_tensors
from latents.data import ObsStatic
from latents.observation import (
    ObsParamsPoint,
    adjust_snr,
)
from latents.ppca.config import PPCASimConfig
from latents.state import LatentsPriorStatic, LatentsRealization


@dataclass
class PPCASimulationResult:
    """Complete output of a PPCA simulation run.

    Bundles the specifications with the sampled outputs
    (obs_params, latents, observations). This is a run artifact analogous
    to a fitted :class:`PPCAModel`.

    Parameters
    ----------
    config : PPCASimConfig
        Experimental design parameters used for simulation.
    obs_params : ObsParamsPoint
        Sampled observation model parameters (C, d, phi).
    latents : LatentsRealization
        Latent variables.
    observations : ObsStatic
        Generated observed data.
    """

    config: PPCASimConfig
    obs_params: ObsParamsPoint
    latents: LatentsRealization
    observations: ObsStatic


def simulate(
    config: PPCASimConfig,
    obs_params: ObsParamsPoint,
) -> PPCASimulationResult:
    """Generate samples from the full probabilistic PCA model.

    Parameters
    ----------
    config : PPCASimConfig
        Experimental design parameters (n_samples, y_dim, x_dim, snr, seed).
    obs_params : ObsParamsPoint
        Observation model parameters. ``phi`` is rescaled to achieve
        ``config.snr``; the input is not modified.

    Returns
    -------
    PPCASimulationResult
        Complete simulation output including config, parameters, latents, observations.

    Raises
    ------
    ValueError
        If ``obs_params.C`` does not have shape ``(config.y_dim, config.x_dim)``.

    Examples
    --------
    >>> import numpy as np
    >>> from latents.observation import ObsParamsPoint
    >>> rng = np.random.default_rng(0)
    >>> obs_params = ObsParamsPoint(
    ...     C=rng.standard_normal((20, 5)),
    ...     d=np.zeros(20),
    ...     phi=np.ones(20),
    ...     y_dims=np.array([20]),
    ...     x_dim=5,
    ... )
    >>> config = PPCASimConfig(
    ...     n_samples=100,
    ...     y_dim=20,
    ...     x_dim=5,
    ...     snr=1.0,
    ...     random_seed=42,
    ... )
    >>> result = simulate(config, obs_params)
    >>> result.observations.data.shape
    (20, 100)
    """
    rng = np.random.default_rng(config.random_seed)
    expected = (config.y_dim, config.x_dim)
    if obs_params.C.shape != expected:
        msg = (
            f"obs_params.C must have shape (y_dim, x_dim)={expected}, "
            f"got {obs_params.C.shape}"
        )
        raise ValueError(msg)
    snr = config.snr

    # adjust snr
    obs_params = adjust_snr(obs_params, snr)

    # Sample latent data from the static
    latents_prior = LatentsPriorStatic()
    latents = latents_prior.sample(config.x_dim, config.n_samples, rng)

    # Generate observed_data
    observations = sample_observations(latents, obs_params, rng)

    return PPCASimulationResult(
        config=config,
        obs_params=obs_params,
        latents=latents,
        observations=observations,
    )


def sample_observations(
    latents: LatentsRealization,
    obs_params: ObsParamsPoint,
    rng: np.random.Generator,
) -> ObsStatic:
    """Generate observed data via the PPCA observation model.

    Parameters
    ----------
    latents : LatentsRealization
        Sampled latent data.
    obs_params : ObsParamsPoint
        PPCA observation model parameters
    rng : numpy.random.Generator
        Numpy random number generator.

    Returns
    -------
    ObsStatic
        Generated observed data.
    """
    # Number of data points
    n_samples = latents.n_samples
    # Dimensionality observed data
    y_dim = obs_params.y_dim

    # Initialize observed data list
    Y = ObsStatic(data=np.zeros((y_dim, n_samples)), dims=obs_params.y_dims.copy())

    C = obs_params.C
    data = latents.data
    d = obs_params.d
    phi = obs_params.phi
    noise = rng.normal(size=(y_dim, n_samples)) / np.sqrt(phi)[:, np.newaxis]

    # Generate observed data
    Y.data = C @ data + d[:, np.newaxis] + noise

    return Y


# --- Serialization helpers ---


def _serialize_config(
    config: PPCASimConfig,
    metadata: dict[str, str],
) -> None:
    """Serialize PPCASimConfig to metadata dicts (in-place)."""
    # metadata
    metadata["config.n_samples"] = str(config.n_samples)
    metadata["config.x_dim"] = str(config.x_dim)
    metadata["config.y_dim"] = str(config.y_dim)
    metadata["config.snr"] = str(config.snr)

    if config.random_seed is not None:
        metadata["config.random_seed"] = json.dumps(config.random_seed)


def _deserialize_config(metadata: dict[str, str]) -> PPCASimConfig:
    """Deserialize PPCASimConfig from tensors and metadata dicts."""
    return PPCASimConfig(
        n_samples=int(metadata["config.n_samples"]),
        y_dim=int(metadata["config.y_dim"]),
        x_dim=int(metadata["config.x_dim"]),
        snr=float(metadata["config.snr"]),
        random_seed=(
            json.loads(metadata["config.random_seed"])
            if "config.random_seed" in metadata
            else None
        ),
    )


def _serialize_obs_params(
    obs_params: ObsParamsPoint,
    tensors: dict[str, np.ndarray],
    metadata: dict[str, str],
) -> None:
    """Serialize ObsParamsPoint to tensor and metadata dicts (in-place)."""
    tensors["obs_params.C"] = obs_params.C
    tensors["obs_params.d"] = obs_params.d
    tensors["obs_params.phi"] = obs_params.phi
    tensors["obs_params.y_dim"] = obs_params.y_dims
    metadata["obs_params.x_dim"] = str(obs_params.x_dim)


def _deserialize_obs_params(
    tensors: dict[str, np.ndarray],
    metadata: dict[str, str],
) -> ObsParamsPoint:
    """Deserialize ObsParamsPoint from tensor and metadata dicts."""
    return ObsParamsPoint(
        C=tensors["obs_params.C"],
        d=tensors["obs_params.d"],
        phi=tensors["obs_params.phi"],
        y_dims=tensors["obs_params.y_dim"],
        x_dim=int(metadata["obs_params.x_dim"]),
    )


# --- Save/Load functions ---


def save_simulation(path: str | os.PathLike[str], result: PPCASimulationResult) -> None:
    """Save complete simulation result to safetensors file.

    Saves the full snapshot: config, obs_params, latents, and
    observations. Use :func:`~latents.ppca.simulation.load_simulation` to restore.

    Parameters
    ----------
    path : str or PathLike
        Output file path (conventionally ends in .safetensors).
    result : PPCASimulationResult
        Complete simulation result to save

    See Also
    --------
    save_simulation_recipe : Save config, obs_params
    """
    tensors: dict[str, np.ndarray] = {}
    metadata: dict[str, str] = {"file_type": "snapshot"}

    # Config
    _serialize_config(result.config, metadata)

    # obs_params
    _serialize_obs_params(result.obs_params, tensors, metadata)

    # latents
    tensors["latents.data"] = result.latents.data

    # observations
    tensors["observations.data"] = result.observations.data
    tensors["observations.dims"] = result.observations.dims

    save_tensors(tensors, path, metadata)


def save_simulation_recipe(
    path: str | os.PathLike[str],
    config: PPCASimConfig,
    obs_params: ObsParamsPoint,
) -> None:
    """Save simulation recipe (config and observation parameters).

    Saves a minimal file that can regenerate the full simulation when
    passed to :func:`~latents.ppca.simulation.simulate`. Requires
    ``config.random_seed`` to be set.

    Parameters
    ----------
    path : str or PathLike
        Output file path (conventionally ends in .safetensors).
    config : PPCASimConfig
        Simulation configuration. Must have random_seed set.
    obs_params : ObsParamsPoint
        Observation parameters passed to
        :func:`~latents.ppca.simulation.simulate`.

    Raises
    ------
    ValueError
        If config.random_seed is None.

    See Also
    --------
    save_simulation : Save complete results (larger file).
    """
    if config.random_seed is None:
        msg = "random_seed required for reproducible recipe"
        raise ValueError(msg)

    tensors: dict[str, np.ndarray] = {}
    metadata: dict[str, str] = {"file_type": "recipe"}

    _serialize_config(config, metadata)
    _serialize_obs_params(obs_params, tensors, metadata)

    save_tensors(tensors, path, metadata)


def load_simulation(path: str | os.PathLike[str]) -> PPCASimulationResult:
    """Load complete simulation from file.

    Parameters
    ----------
    path : str or PathLike
        Path to .safetensors file saved with
        :func:`~latents.ppca.simulation.save_simulation`.

    Returns
    -------
    PPCASimulationResult
        Complete simulation result.

    Raises
    ------
    ValueError
        If file contains only a recipe. Use
        :func:`~latents.ppca.simulation.load_simulation_recipe` and
        :func:`~latents.ppca.simulation.simulate` to regenerate.

    See Also
    --------
    load_simulation_recipe : Load recipe and regenerate via simulate().
    """
    with safe_open(path, framework="numpy") as f:
        metadata = f.metadata()
        tensors = {key: f.get_tensor(key) for key in f.keys()}  # noqa: SIM118

    if metadata.get("file_type") == "recipe":
        msg = (
            "File contains only a recipe (config and obs_params). "
            "Use load_simulation_recipe() and simulate() to regenerate."
        )
        raise ValueError(msg)

    config = _deserialize_config(metadata)

    obs_params = _deserialize_obs_params(tensors, metadata)

    latents = LatentsRealization(data=tensors["latents.data"])

    observations = ObsStatic(
        data=tensors["observations.data"],
        dims=tensors["observations.dims"],
    )

    return PPCASimulationResult(
        config=config,
        obs_params=obs_params,
        latents=latents,
        observations=observations,
    )


def load_simulation_recipe(
    path: str | os.PathLike[str],
) -> tuple[PPCASimConfig, ObsParamsPoint]:
    """Load simulation recipe from file.

    Works for both recipe-only files and full snapshots (extracts just
    the specification).

    Parameters
    ----------
    path : str or PathLike
        Path to .safetensors file.

    Returns
    -------
    config : PPCASimConfig
        Simulation configuration.
    obs_params : ObsParamsPoint
        Observation parameters. For a snapshot, these are the parameters
        after SNR adjustment; :func:`~latents.ppca.simulation.simulate`
        rescales to the same SNR.

    Examples
    --------
    >>> config, obs_params = load_simulation_recipe("simulation.safetensors")
    >>> result = simulate(config, obs_params)  # Regenerate from recipe
    """
    with safe_open(path, framework="numpy") as f:
        metadata = f.metadata()
        tensors = {key: f.get_tensor(key) for key in f.keys()}  # noqa: SIM118

    return _deserialize_config(metadata), _deserialize_obs_params(tensors, metadata)
