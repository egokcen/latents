"""SafeTensors persistence for group factor analysis checkpoints."""

import json
import math
import os

import torch
from safetensors import safe_open

from latents._internal.serialization import (
    atomic_save_file,
    contiguous_tensor,
    parse_group_layout,
)
from latents.distributions import DiagonalGaussianPosterior, GammaPosterior
from latents.gfa.fitting.result import GFAFitHistory, GFAFitStatus
from latents.gfa.fitting.solvers.state import (
    GFACAVIConfiguration,
    GFACAVISolverState,
)
from latents.gfa.fitting.variational import GFAVariationalState
from latents.observation.gaussian import (
    BayesianGaussianObservationPosterior,
    BayesianGaussianObservationPrior,
    GaussianLoadingPosterior,
)
from latents.state import StaticLatentPosterior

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
        "execution",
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


def _checkpoint_tensors(
    prior: BayesianGaussianObservationPrior,
    solver_state: GFACAVISolverState,
) -> dict[str, torch.Tensor]:
    """Collect tensors in the stable CAVI checkpoint schema."""
    observation_posterior = solver_state.variational_state.observation_posterior
    latent_posterior = solver_state.variational_state.latent_posterior
    return {
        "prior.ard_shape": contiguous_tensor(prior.ard_shape),
        "prior.ard_rate": contiguous_tensor(prior.ard_rate),
        "prior.offset_precision": contiguous_tensor(prior.offset_precision),
        "prior.noise_precision_shape": contiguous_tensor(prior.noise_precision_shape),
        "prior.noise_precision_rate": contiguous_tensor(prior.noise_precision_rate),
        "prior.loading_mask": contiguous_tensor(prior.loading_mask),
        "variational.observation.loading_mean": contiguous_tensor(
            observation_posterior.loading.mean
        ),
        "variational.observation.loading_covariance_factor": contiguous_tensor(
            observation_posterior.loading.covariance_factor
        ),
        "variational.observation.ard_shape": contiguous_tensor(
            observation_posterior.ard.shape
        ),
        "variational.observation.ard_rate": contiguous_tensor(
            observation_posterior.ard.rate
        ),
        "variational.observation.offset_mean": contiguous_tensor(
            observation_posterior.offset.mean
        ),
        "variational.observation.offset_std": contiguous_tensor(
            observation_posterior.offset.std
        ),
        "variational.observation.noise_precision_shape": contiguous_tensor(
            observation_posterior.noise_precision.shape
        ),
        "variational.observation.noise_precision_rate": contiguous_tensor(
            observation_posterior.noise_precision.rate
        ),
        "variational.latent.mean": contiguous_tensor(latent_posterior.mean),
        "variational.latent.covariance_cholesky": contiguous_tensor(
            latent_posterior.covariance_cholesky
        ),
        "solver.history_elbo": contiguous_tensor(solver_state.history.elbo),
        "solver.minimum_private_variance": contiguous_tensor(
            solver_state.minimum_private_variance
        ),
    }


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
        Solver state after initialization or a completed iteration.
    """
    status = solver_state.status
    configuration = solver_state.configuration
    metadata = {
        "format": _CHECKPOINT_FORMAT,
        "schema_version": _CHECKPOINT_SCHEMA_VERSION,
        "group_dims": json.dumps(prior.group_layout.dims),
        "group_names": json.dumps(prior.group_layout.names),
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
        "execution": configuration.execution,
    }
    atomic_save_file(_checkpoint_tensors(prior, solver_state), path, metadata)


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
            execution=metadata["execution"],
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
    if prior.group_layout != variational_state.group_layout:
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
    """Load group factor analysis CAVI continuation state.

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
        Solver state at the time the checkpoint was saved.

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
        group_layout = parse_group_layout(metadata, artifact="GFA CAVI checkpoint")
        status, convergence_baseline, configuration = _parse_checkpoint_metadata(
            metadata
        )
        tensors = {key: file.get_tensor(key) for key in tensor_keys}

    prior = BayesianGaussianObservationPrior(
        group_layout=group_layout,
        ard_shape=tensors["prior.ard_shape"],
        ard_rate=tensors["prior.ard_rate"],
        offset_precision=tensors["prior.offset_precision"],
        noise_precision_shape=tensors["prior.noise_precision_shape"],
        noise_precision_rate=tensors["prior.noise_precision_rate"],
        loading_mask=tensors["prior.loading_mask"],
    )
    observation_posterior = BayesianGaussianObservationPosterior(
        loading=GaussianLoadingPosterior(
            group_layout=group_layout,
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
        # A factor mapped from the checkpoint can have a different memory
        # alignment from one allocated by PyTorch. Copy it once so the matrix
        # product that reconstructs the covariance rounds as it did during fitting.
        covariance_cholesky=tensors["variational.latent.covariance_cholesky"].clone(),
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
