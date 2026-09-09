"""SafeTensors persistence for Group Factor Analysis (GFA) models."""

import json
import os

import torch
from safetensors import safe_open
from safetensors.torch import save_file

from latents.data import GroupLayout
from latents.distributions import DiagonalGaussianPosterior, GammaPosterior
from latents.observation.gaussian import (
    BayesianGaussianObservationPosterior,
    BayesianGaussianObservationPrior,
    GaussianLoadingPosterior,
)

# Identify the artifact before interpreting method-specific tensor names.
_FORMAT = "latents.gfa.model"
# Increment when the persisted tensor or metadata schema changes incompatibly.
_SCHEMA_VERSION = "1"

# Version 1 uses exact key sets so missing or unknown state cannot be ignored.
_PRIOR_KEYS = frozenset(
    {
        "prior.ard_shape",
        "prior.ard_rate",
        "prior.offset_precision",
        "prior.noise_precision_shape",
        "prior.noise_precision_rate",
        "prior.loading_mask",
    }
)
_POSTERIOR_KEYS = frozenset(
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
    """Save the persistent state of a GFA model."""
    metadata = {
        "format": _FORMAT,
        "schema_version": _SCHEMA_VERSION,
        "group_dims": json.dumps(prior.layout.dims),
        "group_names": json.dumps(prior.layout.names),
        "is_fitted": "true" if posterior is not None else "false",
    }
    save_file(_model_tensors(prior, posterior), path, metadata=metadata)


def _parse_layout(metadata: dict[str, str]) -> GroupLayout:
    """Construct a group layout from versioned model metadata."""
    if "group_dims" not in metadata or "group_names" not in metadata:
        msg = "GFA model metadata is missing the group layout."
        raise ValueError(msg)

    dims = json.loads(metadata["group_dims"])
    names = json.loads(metadata["group_names"])
    if not isinstance(dims, list):
        msg = "GFA model group dimensions must be a JSON list."
        raise ValueError(msg)
    if names is not None and not isinstance(names, list):
        msg = "GFA model group names must be a JSON list or null."
        raise ValueError(msg)

    try:
        return GroupLayout(
            dims=tuple(dims),
            names=None if names is None else tuple(names),
        )
    except (TypeError, ValueError) as error:
        msg = "GFA model metadata contains an invalid group layout."
        raise ValueError(msg) from error


def _validate_schema(
    metadata: dict[str, str],
    tensor_keys: set[str],
) -> bool:
    """Validate file identity and return whether it contains a fitted model."""
    if metadata.get("format") != _FORMAT:
        msg = "File is not a Latents GFA model."
        raise ValueError(msg)
    if metadata.get("schema_version") != _SCHEMA_VERSION:
        version = metadata.get("schema_version")
        msg = f"Unsupported GFA model schema version: {version!r}."
        raise ValueError(msg)
    fitted_value = metadata.get("is_fitted")
    if fitted_value not in ("true", "false"):
        msg = 'GFA model metadata field "is_fitted" must be "true" or "false".'
        raise ValueError(msg)

    is_fitted = fitted_value == "true"
    expected_keys = _PRIOR_KEYS | (_POSTERIOR_KEYS if is_fitted else frozenset())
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
    """Load persistent GFA model state from a SafeTensors file."""
    try:
        load_device = str(torch.device(device))
    except (TypeError, RuntimeError) as error:
        msg = "device must identify a valid PyTorch device."
        raise ValueError(msg) from error
    with safe_open(path, framework="pt", device=load_device) as file:
        metadata = file.metadata() or {}
        tensor_keys = set(file.keys())
        is_fitted = _validate_schema(metadata, tensor_keys)
        layout = _parse_layout(metadata)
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
