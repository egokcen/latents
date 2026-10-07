"""SafeTensors persistence for Group Factor Analysis simulations."""

import json
import os

import torch
from safetensors import safe_open

from latents._internal.serialization import (
    atomic_save_file,
    contiguous_tensor,
    parse_group_layout,
)
from latents.gfa._simulation._simulation import (
    GFASimulationConfiguration,
    GFASimulationResult,
)
from latents.observation.gaussian import (
    BayesianGaussianObservationPrior,
    BayesianGaussianObservationSample,
    GaussianObservationParams,
)

# Simulation recipes evolve independently of model and solver artifacts.
_RECIPE_FORMAT = "latents.gfa.simulation.recipe"
# Increment when required metadata, tensor keys, shapes, or meanings change.
_RECIPE_SCHEMA_VERSION = "1"
_RECIPE_REQUIRED_METADATA_KEYS = frozenset(
    {
        "format",
        "schema_version",
        "group_dims",
        "group_names",
        "n_samples",
        "sample_shape",
        "signal_to_noise_ratio_kind",
        "seed",
    }
)
_RECIPE_PRIOR_TENSOR_KEYS = frozenset(
    {
        "prior.ard_shape",
        "prior.ard_rate",
        "prior.offset_precision",
        "prior.noise_precision_shape",
        "prior.noise_precision_rate",
        "prior.loading_mask",
    }
)
_SIGNAL_TO_NOISE_RATIO_KEY = "configuration.signal_to_noise_ratio"

# Complete results have their own schema because they preserve realized random
# draws, whereas recipes preserve only the inputs needed to generate those draws.
_RESULT_FORMAT = "latents.gfa.simulation.result"
_RESULT_SCHEMA_VERSION = "1"
_RESULT_REQUIRED_METADATA_KEYS = _RECIPE_REQUIRED_METADATA_KEYS
_RESULT_SAMPLE_TENSOR_KEYS = frozenset(
    {
        "sample.observation.loading",
        "sample.observation.offset",
        "sample.observation.noise_precision",
        "sample.observation.ard",
        "sample.latent_variables",
        "sample.observations",
    }
)


def _validate_configuration_prior(
    configuration: GFASimulationConfiguration,
    prior: BayesianGaussianObservationPrior,
) -> None:
    """Validate relationships spanning a simulation configuration and prior."""
    if configuration.seed is None:
        msg = "A simulation recipe requires a configured seed."
        raise ValueError(msg)

    signal_to_noise_ratio = configuration.signal_to_noise_ratio
    if not isinstance(signal_to_noise_ratio, torch.Tensor):
        return
    if (
        signal_to_noise_ratio.ndim > 0
        and signal_to_noise_ratio.shape[-1] != prior.group_layout.n_groups
    ):
        msg = "signal_to_noise_ratio must have final dimension n_groups."
        raise ValueError(msg)
    if signal_to_noise_ratio.dtype != prior.ard_shape.dtype:
        msg = "signal_to_noise_ratio and prior must have identical dtypes."
        raise ValueError(msg)
    if signal_to_noise_ratio.device != prior.ard_shape.device:
        msg = "signal_to_noise_ratio and prior must be on the same device."
        raise ValueError(msg)


def _recipe_tensors(
    configuration: GFASimulationConfiguration,
    prior: BayesianGaussianObservationPrior,
) -> dict[str, torch.Tensor]:
    """Collect tensors in the stable simulation-recipe schema."""
    tensors = {
        "prior.ard_shape": contiguous_tensor(prior.ard_shape),
        "prior.ard_rate": contiguous_tensor(prior.ard_rate),
        "prior.offset_precision": contiguous_tensor(prior.offset_precision),
        "prior.noise_precision_shape": contiguous_tensor(prior.noise_precision_shape),
        "prior.noise_precision_rate": contiguous_tensor(prior.noise_precision_rate),
        "prior.loading_mask": contiguous_tensor(prior.loading_mask),
    }
    if isinstance(configuration.signal_to_noise_ratio, torch.Tensor):
        tensors[_SIGNAL_TO_NOISE_RATIO_KEY] = contiguous_tensor(
            configuration.signal_to_noise_ratio
        )
    return tensors


def _recipe_metadata(
    configuration: GFASimulationConfiguration,
    prior: BayesianGaussianObservationPrior,
) -> dict[str, str]:
    """Collect string metadata in the stable simulation-recipe schema."""
    signal_to_noise_ratio = configuration.signal_to_noise_ratio
    if signal_to_noise_ratio is None:
        signal_to_noise_ratio_kind = "none"
    elif type(signal_to_noise_ratio) is float:
        signal_to_noise_ratio_kind = "float"
    else:
        signal_to_noise_ratio_kind = "tensor"

    metadata = {
        "format": _RECIPE_FORMAT,
        "schema_version": _RECIPE_SCHEMA_VERSION,
        "group_dims": json.dumps(prior.group_layout.dims),
        "group_names": json.dumps(prior.group_layout.names),
        "n_samples": str(configuration.n_samples),
        "sample_shape": json.dumps(tuple(configuration.sample_shape)),
        "signal_to_noise_ratio_kind": signal_to_noise_ratio_kind,
        "seed": str(configuration.seed),
    }
    if type(signal_to_noise_ratio) is float:
        metadata["signal_to_noise_ratio"] = repr(signal_to_noise_ratio)
    return metadata


def _result_tensors(result: GFASimulationResult) -> dict[str, torch.Tensor]:
    """Collect tensors in the stable simulation-result schema."""
    tensors = _recipe_tensors(result.configuration, result.prior)
    parameters = result.observation_parameters
    tensors.update(
        {
            "sample.observation.loading": contiguous_tensor(parameters.params.loading),
            "sample.observation.offset": contiguous_tensor(parameters.params.offset),
            "sample.observation.noise_precision": contiguous_tensor(
                parameters.params.noise_precision
            ),
            "sample.observation.ard": contiguous_tensor(parameters.ard),
            "sample.latent_variables": contiguous_tensor(result.latent_variables),
            "sample.observations": contiguous_tensor(result.observations),
        }
    )
    return tensors


def _result_metadata(result: GFASimulationResult) -> dict[str, str]:
    """Collect string metadata in the stable simulation-result schema."""
    metadata = _recipe_metadata(result.configuration, result.prior)
    metadata["format"] = _RESULT_FORMAT
    metadata["schema_version"] = _RESULT_SCHEMA_VERSION
    # Unlike a recipe, a complete result does not require a seed for replay.
    metadata["seed"] = json.dumps(result.configuration.seed)
    return metadata


def save_simulation_recipe(
    path: str | os.PathLike[str],
    configuration: GFASimulationConfiguration,
    prior: BayesianGaussianObservationPrior,
) -> None:
    """Save a reproducible Group Factor Analysis simulation recipe.

    Parameters
    ----------
    path : str or PathLike
        Destination SafeTensors file.
    configuration : GFASimulationConfiguration
        Dataset design, signal-to-noise ratio, and configured seed.
    prior : BayesianGaussianObservationPrior
        Observation-model prior used to generate simulation parameters.

    Raises
    ------
    ValueError
        If the configuration has no seed or its tensor signal-to-noise ratio is
        incompatible with the prior.

    Notes
    -----
    The recipe stores no sampled values. Loading it and calling `simulate`
    reproduces the random stream within the same PyTorch environment.
    """
    _validate_configuration_prior(configuration, prior)
    atomic_save_file(
        _recipe_tensors(configuration, prior),
        path,
        _recipe_metadata(configuration, prior),
    )


def save_simulation_result(
    path: str | os.PathLike[str],
    result: GFASimulationResult,
) -> None:
    """Save a complete Group Factor Analysis simulation result.

    Parameters
    ----------
    path : str or PathLike
        Destination SafeTensors file.
    result : GFASimulationResult
        Configuration, prior, and realized simulation tensors to save.

    Raises
    ------
    TypeError
        If `result` is not a :class:`GFASimulationResult` object.

    Notes
    -----
    Serialization intentionally detaches tensors from any autograd graph. The
    original result remains unchanged, while loaded tensors contain only their
    saved values.
    """
    if not isinstance(result, GFASimulationResult):
        msg = "result must be a GFASimulationResult object."
        raise TypeError(msg)
    atomic_save_file(
        _result_tensors(result),
        path,
        _result_metadata(result),
    )


def _validate_recipe_schema(
    metadata: dict[str, str],
    tensor_keys: set[str],
) -> str:
    """Validate recipe identity and return the signal-to-noise ratio kind."""
    if metadata.get("format") != _RECIPE_FORMAT:
        msg = "File is not a Latents GFA simulation recipe."
        raise ValueError(msg)
    if metadata.get("schema_version") != _RECIPE_SCHEMA_VERSION:
        version = metadata.get("schema_version")
        msg = f"Unsupported GFA simulation recipe schema version: {version!r}."
        raise ValueError(msg)

    missing_metadata = _RECIPE_REQUIRED_METADATA_KEYS - metadata.keys()
    if missing_metadata:
        msg = (
            "GFA simulation recipe metadata schema is invalid: "
            f"missing {sorted(missing_metadata)}."
        )
        raise ValueError(msg)

    signal_to_noise_ratio_kind = metadata["signal_to_noise_ratio_kind"]
    if signal_to_noise_ratio_kind not in ("none", "float", "tensor"):
        msg = "GFA simulation recipe signal-to-noise ratio kind is invalid."
        raise ValueError(msg)
    if (
        signal_to_noise_ratio_kind == "float"
        and "signal_to_noise_ratio" not in metadata
    ):
        msg = "GFA simulation recipe float signal-to-noise ratio is missing."
        raise ValueError(msg)

    expected_tensor_keys = _RECIPE_PRIOR_TENSOR_KEYS | (
        {_SIGNAL_TO_NOISE_RATIO_KEY}
        if signal_to_noise_ratio_kind == "tensor"
        else set()
    )
    missing_tensors = expected_tensor_keys - tensor_keys
    unexpected_tensors = tensor_keys - expected_tensor_keys
    if missing_tensors or unexpected_tensors:
        details = []
        if missing_tensors:
            details.append(f"missing {sorted(missing_tensors)}")
        if unexpected_tensors:
            details.append(f"unexpected {sorted(unexpected_tensors)}")
        msg = f"GFA simulation recipe tensor schema is invalid: {', '.join(details)}."
        raise ValueError(msg)
    return signal_to_noise_ratio_kind


def _parse_configuration(
    metadata: dict[str, str],
    tensors: dict[str, torch.Tensor],
    signal_to_noise_ratio_kind: str,
    *,
    artifact: str,
) -> GFASimulationConfiguration:
    """Construct a simulation configuration from serialized contents."""
    try:
        if signal_to_noise_ratio_kind == "none":
            signal_to_noise_ratio = None
        elif signal_to_noise_ratio_kind == "float":
            signal_to_noise_ratio = float(metadata["signal_to_noise_ratio"])
        else:
            signal_to_noise_ratio = tensors[_SIGNAL_TO_NOISE_RATIO_KEY]

        sample_shape = json.loads(metadata["sample_shape"])
        if not isinstance(sample_shape, list):
            msg = "sample_shape must be a JSON list."
            raise ValueError(msg)
        return GFASimulationConfiguration(
            n_samples=int(metadata["n_samples"]),
            sample_shape=tuple(sample_shape),
            signal_to_noise_ratio=signal_to_noise_ratio,
            seed=json.loads(metadata["seed"]),
        )
    except (TypeError, ValueError) as error:
        msg = f"{artifact} configuration metadata is invalid."
        raise ValueError(msg) from error


def load_simulation_recipe(
    path: str | os.PathLike[str],
    *,
    device: torch.device | str = "cpu",
) -> tuple[GFASimulationConfiguration, BayesianGaussianObservationPrior]:
    """Load a Group Factor Analysis simulation recipe.

    Parameters
    ----------
    path : str or PathLike
        Saved SafeTensors recipe file.
    device : torch.device or str, default "cpu"
        Device onto which prior and configuration tensors are loaded.

    Returns
    -------
    configuration : GFASimulationConfiguration
        Saved simulation configuration.
    prior : BayesianGaussianObservationPrior
        Saved observation-model prior.

    Raises
    ------
    ValueError
        If the recipe schema or contents are invalid, or `device` cannot be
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
        signal_to_noise_ratio_kind = _validate_recipe_schema(metadata, tensor_keys)
        group_layout = parse_group_layout(metadata, artifact="GFA simulation recipe")
        tensors = {key: file.get_tensor(key) for key in tensor_keys}

    configuration = _parse_configuration(
        metadata,
        tensors,
        signal_to_noise_ratio_kind,
        artifact="GFA simulation recipe",
    )
    prior = BayesianGaussianObservationPrior(
        group_layout=group_layout,
        ard_shape=tensors["prior.ard_shape"],
        ard_rate=tensors["prior.ard_rate"],
        offset_precision=tensors["prior.offset_precision"],
        noise_precision_shape=tensors["prior.noise_precision_shape"],
        noise_precision_rate=tensors["prior.noise_precision_rate"],
        loading_mask=tensors["prior.loading_mask"],
    )
    _validate_configuration_prior(configuration, prior)
    return configuration, prior


def _validate_result_schema(
    metadata: dict[str, str],
    tensor_keys: set[str],
) -> str:
    """Validate result identity and return the signal-to-noise ratio kind."""
    if metadata.get("format") != _RESULT_FORMAT:
        msg = "File is not a Latents GFA simulation result."
        raise ValueError(msg)
    if metadata.get("schema_version") != _RESULT_SCHEMA_VERSION:
        version = metadata.get("schema_version")
        msg = f"Unsupported GFA simulation result schema version: {version!r}."
        raise ValueError(msg)

    missing_metadata = _RESULT_REQUIRED_METADATA_KEYS - metadata.keys()
    if missing_metadata:
        msg = (
            "GFA simulation result metadata schema is invalid: "
            f"missing {sorted(missing_metadata)}."
        )
        raise ValueError(msg)

    signal_to_noise_ratio_kind = metadata["signal_to_noise_ratio_kind"]
    if signal_to_noise_ratio_kind not in ("none", "float", "tensor"):
        msg = "GFA simulation result signal-to-noise ratio kind is invalid."
        raise ValueError(msg)
    if (
        signal_to_noise_ratio_kind == "float"
        and "signal_to_noise_ratio" not in metadata
    ):
        msg = "GFA simulation result float signal-to-noise ratio is missing."
        raise ValueError(msg)

    expected_tensor_keys = _RECIPE_PRIOR_TENSOR_KEYS | _RESULT_SAMPLE_TENSOR_KEYS
    if signal_to_noise_ratio_kind == "tensor":
        expected_tensor_keys = expected_tensor_keys | {_SIGNAL_TO_NOISE_RATIO_KEY}
    missing_tensors = expected_tensor_keys - tensor_keys
    unexpected_tensors = tensor_keys - expected_tensor_keys
    if missing_tensors or unexpected_tensors:
        details = []
        if missing_tensors:
            details.append(f"missing {sorted(missing_tensors)}")
        if unexpected_tensors:
            details.append(f"unexpected {sorted(unexpected_tensors)}")
        msg = f"GFA simulation result tensor schema is invalid: {', '.join(details)}."
        raise ValueError(msg)
    return signal_to_noise_ratio_kind


def load_simulation_result(
    path: str | os.PathLike[str],
    *,
    device: torch.device | str = "cpu",
) -> GFASimulationResult:
    """Load a complete Group Factor Analysis simulation result.

    Parameters
    ----------
    path : str or PathLike
        Saved SafeTensors simulation-result file.
    device : torch.device or str, default "cpu"
        Device onto which all tensors are loaded.

    Returns
    -------
    GFASimulationResult
        Saved configuration, prior, observation parameters, latent variables,
        and observations.

    Raises
    ------
    ValueError
        If the result schema or contents are invalid, or `device` cannot be
        interpreted as a PyTorch device.

    Notes
    -----
    Loaded tensors are values without an autograd history, even when the saved
    result originated from a reparameterized simulation.
    """
    try:
        load_device = str(torch.device(device))
    except (TypeError, RuntimeError) as error:
        msg = "device must identify a valid PyTorch device."
        raise ValueError(msg) from error

    with safe_open(path, framework="pt", device=load_device) as file:
        metadata = file.metadata() or {}
        tensor_keys = set(file.keys())
        signal_to_noise_ratio_kind = _validate_result_schema(metadata, tensor_keys)
        group_layout = parse_group_layout(metadata, artifact="GFA simulation result")
        tensors = {key: file.get_tensor(key) for key in tensor_keys}

    configuration = _parse_configuration(
        metadata,
        tensors,
        signal_to_noise_ratio_kind,
        artifact="GFA simulation result",
    )
    prior = BayesianGaussianObservationPrior(
        group_layout=group_layout,
        ard_shape=tensors["prior.ard_shape"],
        ard_rate=tensors["prior.ard_rate"],
        offset_precision=tensors["prior.offset_precision"],
        noise_precision_shape=tensors["prior.noise_precision_shape"],
        noise_precision_rate=tensors["prior.noise_precision_rate"],
        loading_mask=tensors["prior.loading_mask"],
    )
    observation_parameters = BayesianGaussianObservationSample(
        group_layout=group_layout,
        params=GaussianObservationParams(
            loading=tensors["sample.observation.loading"],
            offset=tensors["sample.observation.offset"],
            noise_precision=tensors["sample.observation.noise_precision"],
        ),
        ard=tensors["sample.observation.ard"],
        loading_mask=prior.loading_mask,
    )
    return GFASimulationResult(
        configuration=configuration,
        prior=prior,
        observation_parameters=observation_parameters,
        latent_variables=tensors["sample.latent_variables"],
        observations=tensors["sample.observations"],
    )
