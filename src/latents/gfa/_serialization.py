"""SafeTensors persistence for Group Factor Analysis (GFA) artifacts."""

import json
import math
import os
import tempfile
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file

from latents.data import GroupLayout
from latents.distributions import DiagonalGaussianPosterior, GammaPosterior
from latents.gfa.fitting.result import GFAFitHistory, GFAFitStatus
from latents.gfa.fitting.solvers.state import GFACAVIConfiguration, GFACAVISolverState
from latents.gfa.fitting.variational import GFAVariationalState
from latents.observation.gaussian import (
    BayesianGaussianObservationPosterior,
    BayesianGaussianObservationPrior,
    GaussianLoadingPosterior,
)
from latents.state import StaticLatentPosterior

# Identify the artifact before interpreting method-specific tensor names.
_MODEL_FORMAT = "latents.gfa.model"
# Increment when the persisted tensor or metadata schema changes incompatibly.
_MODEL_SCHEMA_VERSION = "1"
# Version 1 uses exact key sets so missing or unknown state cannot be ignored.
_MODEL_PRIOR_KEYS = frozenset(
    {
        "prior.ard_shape",
        "prior.ard_rate",
        "prior.offset_precision",
        "prior.noise_precision_shape",
        "prior.noise_precision_rate",
        "prior.loading_mask",
    }
)
_MODEL_POSTERIOR_KEYS = frozenset(
    {
        "posterior.loading_mean",
        "posterior.loading_covariance_factor",
        "posterior.ard_shape",
        "posterior.ard_rate",
        "posterior.offset_mean",
        "posterior.offset_std",
        "posterior.noise_precision_shape",
        "posterior.noise_precision_rate",
    }
)

# Checkpoints are execution artifacts and evolve independently of model files.
_CHECKPOINT_FORMAT = "latents.gfa.cavi.checkpoint"
_CHECKPOINT_SCHEMA_VERSION = "1"
_CHECKPOINT_REQUIRED_METADATA_KEYS = frozenset(
    {
        "format",
        "schema_version",
        "group_dims",
        "group_names",
        "completed_iterations",
        "stop_reason",
        "elbo_decreased",
        "private_variance_floor_applied",
        "convergence_baseline",
        "relative_tolerance",
        "absolute_tolerance",
        "minimum_private_variance_fraction",
    }
)
_CHECKPOINT_TENSOR_KEYS = frozenset(
    {
        "prior.ard_shape",
        "prior.ard_rate",
        "prior.offset_precision",
        "prior.noise_precision_shape",
        "prior.noise_precision_rate",
        "prior.loading_mask",
        "variational.observation.loading_mean",
        "variational.observation.loading_covariance_factor",
        "variational.observation.ard_shape",
        "variational.observation.ard_rate",
        "variational.observation.offset_mean",
        "variational.observation.offset_std",
        "variational.observation.noise_precision_shape",
        "variational.observation.noise_precision_rate",
        "variational.latent.mean",
        "variational.latent.covariance_cholesky",
        "solver.history_elbo",
        "solver.minimum_private_variance",
    }
)


def _contiguous(tensor: torch.Tensor) -> torch.Tensor:
    """Return a detached, contiguous tensor for SafeTensors."""
    return tensor.detach().contiguous()


def _model_tensors(
    prior: BayesianGaussianObservationPrior,
    posterior: BayesianGaussianObservationPosterior | None,
) -> dict[str, torch.Tensor]:
    """Collect tensors in the stable model-file schema."""
    tensors = {
        "prior.ard_shape": _contiguous(prior.ard_shape),
        "prior.ard_rate": _contiguous(prior.ard_rate),
        "prior.offset_precision": _contiguous(prior.offset_precision),
        "prior.noise_precision_shape": _contiguous(prior.noise_precision_shape),
        "prior.noise_precision_rate": _contiguous(prior.noise_precision_rate),
        "prior.loading_mask": _contiguous(prior.loading_mask),
    }
    if posterior is None:
        return tensors

    tensors.update(
        {
            "posterior.loading_mean": _contiguous(posterior.loading.mean),
            "posterior.loading_covariance_factor": _contiguous(
                posterior.loading.covariance_factor
            ),
            "posterior.ard_shape": _contiguous(posterior.ard.shape),
            "posterior.ard_rate": _contiguous(posterior.ard.rate),
            "posterior.offset_mean": _contiguous(posterior.offset.mean),
            "posterior.offset_std": _contiguous(posterior.offset.std),
            "posterior.noise_precision_shape": _contiguous(
                posterior.noise_precision.shape
            ),
            "posterior.noise_precision_rate": _contiguous(
                posterior.noise_precision.rate
            ),
        }
    )
    return tensors


def save_gfa_model(
    path: str | os.PathLike[str],
    prior: BayesianGaussianObservationPrior,
    posterior: BayesianGaussianObservationPosterior | None,
) -> None:
    """Save the persistent state of a Group Factor Analysis model.

    Parameters
    ----------
    path : str or PathLike
        Destination SafeTensors file.
    prior : BayesianGaussianObservationPrior
        Observation-model prior.
    posterior : BayesianGaussianObservationPosterior or None
        Fitted observation posterior. `None` records an unfitted model.
    """
    metadata = {
        "format": _MODEL_FORMAT,
        "schema_version": _MODEL_SCHEMA_VERSION,
        "group_dims": json.dumps(prior.layout.dims),
        "group_names": json.dumps(prior.layout.names),
        "is_fitted": "true" if posterior is not None else "false",
    }
    save_file(_model_tensors(prior, posterior), path, metadata=metadata)


def _parse_layout(metadata: dict[str, str], *, artifact: str) -> GroupLayout:
    """Construct a group layout from versioned artifact metadata."""
    if "group_dims" not in metadata or "group_names" not in metadata:
        msg = f"{artifact} metadata is missing the group layout."
        raise ValueError(msg)

    dims = json.loads(metadata["group_dims"])
    names = json.loads(metadata["group_names"])
    if not isinstance(dims, list):
        msg = f"{artifact} group dimensions must be a JSON list."
        raise ValueError(msg)
    if names is not None and not isinstance(names, list):
        msg = f"{artifact} group names must be a JSON list or null."
        raise ValueError(msg)

    try:
        return GroupLayout(
            dims=tuple(dims),
            names=None if names is None else tuple(names),
        )
    except (TypeError, ValueError) as error:
        msg = f"{artifact} metadata contains an invalid group layout."
        raise ValueError(msg) from error


def _validate_schema(
    metadata: dict[str, str],
    tensor_keys: set[str],
) -> bool:
    """Validate file identity and return whether it contains a fitted model."""
    if metadata.get("format") != _MODEL_FORMAT:
        msg = "File is not a Latents GFA model."
        raise ValueError(msg)
    if metadata.get("schema_version") != _MODEL_SCHEMA_VERSION:
        version = metadata.get("schema_version")
        msg = f"Unsupported GFA model schema version: {version!r}."
        raise ValueError(msg)
    fitted_value = metadata.get("is_fitted")
    if fitted_value not in ("true", "false"):
        msg = 'GFA model metadata field "is_fitted" must be "true" or "false".'
        raise ValueError(msg)

    is_fitted = fitted_value == "true"
    expected_keys = _MODEL_PRIOR_KEYS | (
        _MODEL_POSTERIOR_KEYS if is_fitted else frozenset()
    )
    missing_keys = expected_keys - tensor_keys
    unexpected_keys = tensor_keys - expected_keys
    if missing_keys or unexpected_keys:
        details = []
        if missing_keys:
            details.append(f"missing {sorted(missing_keys)}")
        if unexpected_keys:
            details.append(f"unexpected {sorted(unexpected_keys)}")
        msg = f"GFA model tensor schema is invalid: {', '.join(details)}."
        raise ValueError(msg)
    return is_fitted


def load_gfa_model(
    path: str | os.PathLike[str],
    *,
    device: torch.device | str = "cpu",
) -> tuple[
    BayesianGaussianObservationPrior,
    BayesianGaussianObservationPosterior | None,
]:
    """Load persistent Group Factor Analysis model state.

    Parameters
    ----------
    path : str or PathLike
        Saved SafeTensors model file.
    device : torch.device or str, default "cpu"
        Device onto which tensors are loaded.

    Returns
    -------
    prior : BayesianGaussianObservationPrior
        Saved observation-model prior.
    posterior : BayesianGaussianObservationPosterior or None
        Saved fitted posterior, or `None` for an unfitted model.

    Raises
    ------
    ValueError
        If the model schema or contents are invalid, or `device` cannot be
        interpreted as a PyTorch device.
    """
    try:
        load_device = str(torch.device(device))
    except (TypeError, RuntimeError) as error:
        msg = "device must identify a valid PyTorch device."
        raise ValueError(msg) from error
    with safe_open(path, framework="pt", device=load_device) as file:
        metadata = file.metadata() or {}
        tensor_keys = set(file.keys())
        is_fitted = _validate_schema(metadata, tensor_keys)
        layout = _parse_layout(metadata, artifact="GFA model")
        tensors = {key: file.get_tensor(key) for key in tensor_keys}

    prior = BayesianGaussianObservationPrior(
        layout=layout,
        ard_shape=tensors["prior.ard_shape"],
        ard_rate=tensors["prior.ard_rate"],
        offset_precision=tensors["prior.offset_precision"],
        noise_precision_shape=tensors["prior.noise_precision_shape"],
        noise_precision_rate=tensors["prior.noise_precision_rate"],
        loading_mask=tensors["prior.loading_mask"],
    )
    if not is_fitted:
        return prior, None

    posterior = BayesianGaussianObservationPosterior(
        loading=GaussianLoadingPosterior(
            layout=layout,
            mean=tensors["posterior.loading_mean"],
            covariance_factor=tensors["posterior.loading_covariance_factor"],
            loading_mask=prior.loading_mask,
        ),
        ard=GammaPosterior(
            shape=tensors["posterior.ard_shape"],
            rate=tensors["posterior.ard_rate"],
        ),
        offset=DiagonalGaussianPosterior(
            mean=tensors["posterior.offset_mean"],
            std=tensors["posterior.offset_std"],
        ),
        noise_precision=GammaPosterior(
            shape=tensors["posterior.noise_precision_shape"],
            rate=tensors["posterior.noise_precision_rate"],
        ),
    )
    return prior, posterior


def _checkpoint_tensors(
    prior: BayesianGaussianObservationPrior,
    solver_state: GFACAVISolverState,
) -> dict[str, torch.Tensor]:
    """Collect tensors in the stable CAVI checkpoint schema."""
    observation_posterior = solver_state.variational_state.observation_posterior
    latent_posterior = solver_state.variational_state.latent_posterior
    return {
        "prior.ard_shape": _contiguous(prior.ard_shape),
        "prior.ard_rate": _contiguous(prior.ard_rate),
        "prior.offset_precision": _contiguous(prior.offset_precision),
        "prior.noise_precision_shape": _contiguous(prior.noise_precision_shape),
        "prior.noise_precision_rate": _contiguous(prior.noise_precision_rate),
        "prior.loading_mask": _contiguous(prior.loading_mask),
        "variational.observation.loading_mean": _contiguous(
            observation_posterior.loading.mean
        ),
        "variational.observation.loading_covariance_factor": _contiguous(
            observation_posterior.loading.covariance_factor
        ),
        "variational.observation.ard_shape": _contiguous(
            observation_posterior.ard.shape
        ),
        "variational.observation.ard_rate": _contiguous(observation_posterior.ard.rate),
        "variational.observation.offset_mean": _contiguous(
            observation_posterior.offset.mean
        ),
        "variational.observation.offset_std": _contiguous(
            observation_posterior.offset.std
        ),
        "variational.observation.noise_precision_shape": _contiguous(
            observation_posterior.noise_precision.shape
        ),
        "variational.observation.noise_precision_rate": _contiguous(
            observation_posterior.noise_precision.rate
        ),
        "variational.latent.mean": _contiguous(latent_posterior.mean),
        "variational.latent.covariance_cholesky": _contiguous(
            latent_posterior.covariance_cholesky
        ),
        "solver.history_elbo": _contiguous(solver_state.history.elbo),
        "solver.minimum_private_variance": _contiguous(
            solver_state.minimum_private_variance
        ),
    }


def _atomic_save_file(
    tensors: dict[str, torch.Tensor],
    path: str | os.PathLike[str],
    metadata: dict[str, str],
) -> None:
    """Write SafeTensors data before atomically replacing its destination.

    Parameters
    ----------
    tensors : dict of str to Tensor
        Dense tensor values keyed by their schema names.
    path : str or PathLike
        Destination file.
    metadata : dict of str to str
        String metadata stored in the SafeTensors header.

    Notes
    -----
    The temporary file resides beside the destination so `os.replace` operates
    within one filesystem. Failure before replacement preserves any existing
    destination, and the `finally` block removes the temporary file when the
    process remains alive.
    """
    destination = Path(path)
    file_descriptor, temporary_path = tempfile.mkstemp(
        dir=destination.parent,
        prefix=f".{destination.name}.",
        suffix=".tmp",
    )
    os.close(file_descriptor)
    try:
        save_file(tensors, temporary_path, metadata=metadata)
        os.replace(temporary_path, destination)
    finally:
        Path(temporary_path).unlink(missing_ok=True)


def save_gfa_cavi_checkpoint(
    path: str | os.PathLike[str],
    prior: BayesianGaussianObservationPrior,
    solver_state: GFACAVISolverState,
) -> None:
    """Save a complete GFA coordinate ascent variational inference checkpoint.

    Parameters
    ----------
    path : str or PathLike
        Destination SafeTensors file.
    prior : BayesianGaussianObservationPrior
        Observation-model prior used by the fit.
    solver_state : GFACAVISolverState
        Solver state at a completed coordinate-cycle boundary.
    """
    status = solver_state.status
    configuration = solver_state.configuration
    metadata = {
        "format": _CHECKPOINT_FORMAT,
        "schema_version": _CHECKPOINT_SCHEMA_VERSION,
        "group_dims": json.dumps(prior.layout.dims),
        "group_names": json.dumps(prior.layout.names),
        "completed_iterations": str(status.completed_iterations),
        "stop_reason": json.dumps(status.stop_reason),
        "elbo_decreased": "true" if status.elbo_decreased else "false",
        "private_variance_floor_applied": (
            "true" if status.private_variance_floor_applied else "false"
        ),
        "convergence_baseline": repr(solver_state.convergence_baseline),
        "relative_tolerance": repr(configuration.relative_tolerance),
        "absolute_tolerance": repr(configuration.absolute_tolerance),
        "minimum_private_variance_fraction": repr(
            configuration.minimum_private_variance_fraction
        ),
    }
    _atomic_save_file(_checkpoint_tensors(prior, solver_state), path, metadata)


def _validate_checkpoint_schema(
    metadata: dict[str, str],
    tensor_keys: set[str],
) -> None:
    """Validate checkpoint identity and its required key sets."""
    if metadata.get("format") != _CHECKPOINT_FORMAT:
        msg = "File is not a Latents GFA CAVI checkpoint."
        raise ValueError(msg)
    if metadata.get("schema_version") != _CHECKPOINT_SCHEMA_VERSION:
        version = metadata.get("schema_version")
        msg = f"Unsupported GFA CAVI checkpoint schema version: {version!r}."
        raise ValueError(msg)

    missing_metadata = _CHECKPOINT_REQUIRED_METADATA_KEYS - metadata.keys()
    if missing_metadata:
        msg = (
            "GFA CAVI checkpoint metadata schema is invalid: "
            f"missing {sorted(missing_metadata)}."
        )
        raise ValueError(msg)

    missing_tensors = _CHECKPOINT_TENSOR_KEYS - tensor_keys
    unexpected_tensors = tensor_keys - _CHECKPOINT_TENSOR_KEYS
    if missing_tensors or unexpected_tensors:
        details = []
        if missing_tensors:
            details.append(f"missing {sorted(missing_tensors)}")
        if unexpected_tensors:
            details.append(f"unexpected {sorted(unexpected_tensors)}")
        msg = f"GFA CAVI checkpoint tensor schema is invalid: {', '.join(details)}."
        raise ValueError(msg)


def _metadata_bool(metadata: dict[str, str], key: str) -> bool:
    """Parse a Boolean checkpoint metadata field."""
    value = metadata[key]
    if value not in ("true", "false"):
        msg = f'GFA CAVI checkpoint metadata field "{key}" is invalid.'
        raise ValueError(msg)
    return value == "true"


def _parse_checkpoint_metadata(
    metadata: dict[str, str],
) -> tuple[GFAFitStatus, float, GFACAVIConfiguration]:
    """Construct typed solver metadata from the checkpoint schema."""
    try:
        status = GFAFitStatus(
            completed_iterations=int(metadata["completed_iterations"]),
            stop_reason=json.loads(metadata["stop_reason"]),
            elbo_decreased=_metadata_bool(metadata, "elbo_decreased"),
            private_variance_floor_applied=_metadata_bool(
                metadata, "private_variance_floor_applied"
            ),
        )
        convergence_baseline = float(metadata["convergence_baseline"])
        if not math.isfinite(convergence_baseline):
            msg = "convergence_baseline must be finite."
            raise ValueError(msg)
        configuration = GFACAVIConfiguration(
            relative_tolerance=float(metadata["relative_tolerance"]),
            absolute_tolerance=float(metadata["absolute_tolerance"]),
            minimum_private_variance_fraction=float(
                metadata["minimum_private_variance_fraction"]
            ),
        )
    except (TypeError, ValueError) as error:
        msg = "GFA CAVI checkpoint metadata is invalid."
        raise ValueError(msg) from error
    return status, convergence_baseline, configuration


def _validate_checkpoint_contents(
    prior: BayesianGaussianObservationPrior,
    solver_state: GFACAVISolverState,
) -> None:
    """Validate relationships not enforced by the component constructors."""
    variational_state = solver_state.variational_state
    if prior.layout != variational_state.layout:
        msg = "Checkpoint prior and variational state have different group layouts."
        raise ValueError(msg)
    if prior.ard_shape.shape[1] != variational_state.latent_dim:
        msg = "Checkpoint prior and variational state have different latent dimensions."
        raise ValueError(msg)
    if prior.ard_shape.dtype != variational_state.dtype:
        msg = "Checkpoint prior and variational state have different dtypes."
        raise ValueError(msg)
    if prior.ard_shape.device != variational_state.device:
        msg = "Checkpoint prior and variational state are on different devices."
        raise ValueError(msg)
    if not torch.equal(
        prior.loading_mask,
        variational_state.observation_posterior.loading.loading_mask,
    ):
        msg = "Checkpoint prior and variational state have different loading masks."
        raise ValueError(msg)
    if (
        solver_state.history.elbo.shape[0]
        != solver_state.status.completed_iterations + 1
    ):
        msg = "Checkpoint history is inconsistent with the completed iteration count."
        raise ValueError(msg)
    if solver_state.history.elbo.dtype != variational_state.dtype:
        msg = "Checkpoint history and variational state have different dtypes."
        raise ValueError(msg)
    if solver_state.history.elbo.device != variational_state.device:
        msg = "Checkpoint history and variational state are on different devices."
        raise ValueError(msg)
    expected_variance_shape = (variational_state.observation_dim,)
    if solver_state.minimum_private_variance.shape != expected_variance_shape:
        msg = "Checkpoint private-variance bound has an invalid shape."
        raise ValueError(msg)
    if solver_state.minimum_private_variance.dtype != variational_state.dtype:
        msg = "Checkpoint private-variance bound has an incompatible dtype."
        raise ValueError(msg)
    if solver_state.minimum_private_variance.device != variational_state.device:
        msg = "Checkpoint private-variance bound is on an incompatible device."
        raise ValueError(msg)


def load_gfa_cavi_checkpoint(
    path: str | os.PathLike[str],
    *,
    device: torch.device | str = "cpu",
) -> tuple[BayesianGaussianObservationPrior, GFACAVISolverState]:
    """Load Group Factor Analysis CAVI continuation state.

    CAVI is coordinate ascent variational inference.

    Parameters
    ----------
    path : str or PathLike
        Saved SafeTensors checkpoint file.
    device : torch.device or str, default "cpu"
        Device onto which tensors are loaded.

    Returns
    -------
    prior : BayesianGaussianObservationPrior
        Observation-model prior used by the saved fit.
    solver_state : GFACAVISolverState
        Solver state at the saved coordinate-cycle boundary.

    Raises
    ------
    ValueError
        If the checkpoint schema or contents are invalid, or `device` cannot be
        interpreted as a PyTorch device.
    """
    try:
        load_device = str(torch.device(device))
    except (TypeError, RuntimeError) as error:
        msg = "device must identify a valid PyTorch device."
        raise ValueError(msg) from error

    with safe_open(path, framework="pt", device=load_device) as file:
        metadata = file.metadata() or {}
        tensor_keys = set(file.keys())
        _validate_checkpoint_schema(metadata, tensor_keys)
        layout = _parse_layout(metadata, artifact="GFA CAVI checkpoint")
        status, convergence_baseline, configuration = _parse_checkpoint_metadata(
            metadata
        )
        tensors = {key: file.get_tensor(key) for key in tensor_keys}

    prior = BayesianGaussianObservationPrior(
        layout=layout,
        ard_shape=tensors["prior.ard_shape"],
        ard_rate=tensors["prior.ard_rate"],
        offset_precision=tensors["prior.offset_precision"],
        noise_precision_shape=tensors["prior.noise_precision_shape"],
        noise_precision_rate=tensors["prior.noise_precision_rate"],
        loading_mask=tensors["prior.loading_mask"],
    )
    observation_posterior = BayesianGaussianObservationPosterior(
        loading=GaussianLoadingPosterior(
            layout=layout,
            mean=tensors["variational.observation.loading_mean"],
            covariance_factor=tensors[
                "variational.observation.loading_covariance_factor"
            ],
            loading_mask=prior.loading_mask,
        ),
        ard=GammaPosterior(
            shape=tensors["variational.observation.ard_shape"],
            rate=tensors["variational.observation.ard_rate"],
        ),
        offset=DiagonalGaussianPosterior(
            mean=tensors["variational.observation.offset_mean"],
            std=tensors["variational.observation.offset_std"],
        ),
        noise_precision=GammaPosterior(
            shape=tensors["variational.observation.noise_precision_shape"],
            rate=tensors["variational.observation.noise_precision_rate"],
        ),
    )
    latent_posterior = StaticLatentPosterior(
        mean=tensors["variational.latent.mean"],
        covariance_cholesky=tensors["variational.latent.covariance_cholesky"],
    )
    variational_state = GFAVariationalState(
        observation_posterior=observation_posterior,
        latent_posterior=latent_posterior,
    )
    solver_state = GFACAVISolverState(
        variational_state=variational_state,
        history=GFAFitHistory(elbo=tensors["solver.history_elbo"]),
        status=status,
        convergence_baseline=convergence_baseline,
        minimum_private_variance=tensors["solver.minimum_private_variance"],
        configuration=configuration,
    )
    _validate_checkpoint_contents(prior, solver_state)
    return prior, solver_state
