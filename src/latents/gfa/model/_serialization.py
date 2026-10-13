"""SafeTensors persistence for group factor analysis models."""

import json
import os

import torch
from safetensors import safe_open

from latents._internal.serialization import (
    atomic_save_file,
    contiguous_tensor,
    parse_group_layout,
)
from latents.distributions import DiagonalGaussianPosterior, GammaPosterior
from latents.observation.gaussian import (
    BayesianGaussianObservationPosterior,
    BayesianGaussianObservationPrior,
    GaussianLoadingPosterior,
)

# Identify the artifact before interpreting method-specific tensor names.
_MODEL_FORMAT = "latents.gfa.model"
# Increment when the persisted tensor or metadata schema changes incompatibly.
_MODEL_SCHEMA_VERSION = "1"
# Use exact key sets so missing or unknown state cannot be ignored.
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


def _model_tensors(
    prior: BayesianGaussianObservationPrior,
    posterior: BayesianGaussianObservationPosterior | None,
) -> dict[str, torch.Tensor]:
    """Collect tensors in the stable model-file schema."""
    tensors = {
        "prior.ard_shape": contiguous_tensor(prior.ard_shape),
        "prior.ard_rate": contiguous_tensor(prior.ard_rate),
        "prior.offset_precision": contiguous_tensor(prior.offset_precision),
        "prior.noise_precision_shape": contiguous_tensor(prior.noise_precision_shape),
        "prior.noise_precision_rate": contiguous_tensor(prior.noise_precision_rate),
        "prior.loading_mask": contiguous_tensor(prior.loading_mask),
    }
    if posterior is None:
        return tensors

    tensors.update(
        {
            "posterior.loading_mean": contiguous_tensor(posterior.loading.mean),
            "posterior.loading_covariance_factor": contiguous_tensor(
                posterior.loading.covariance_factor
            ),
            "posterior.ard_shape": contiguous_tensor(posterior.ard.shape),
            "posterior.ard_rate": contiguous_tensor(posterior.ard.rate),
            "posterior.offset_mean": contiguous_tensor(posterior.offset.mean),
            "posterior.offset_std": contiguous_tensor(posterior.offset.std),
            "posterior.noise_precision_shape": contiguous_tensor(
                posterior.noise_precision.shape
            ),
            "posterior.noise_precision_rate": contiguous_tensor(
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
    """Save the persistent state of a group factor analysis model.

    Parameters
    ----------
    path : str or PathLike
        Destination SafeTensors file.
    prior : BayesianGaussianObservationPrior
        Observation-model prior.
    posterior : BayesianGaussianObservationPosterior or None
        Fitted observation posterior. `None` records an unfitted model.

    Notes
    -----
    The completed file atomically replaces any existing destination. A failure
    before replacement therefore preserves the previous model file.
    """
    metadata = {
        "format": _MODEL_FORMAT,
        "schema_version": _MODEL_SCHEMA_VERSION,
        "group_dims": json.dumps(prior.group_layout.dims),
        "group_names": json.dumps(prior.group_layout.names),
        "is_fitted": "true" if posterior is not None else "false",
    }
    atomic_save_file(_model_tensors(prior, posterior), path, metadata)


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
    """Load persistent group factor analysis model state.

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
        group_layout = parse_group_layout(metadata, artifact="GFA model")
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
    if not is_fitted:
        return prior, None

    posterior = BayesianGaussianObservationPosterior(
        loading=GaussianLoadingPosterior(
            group_layout=group_layout,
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
