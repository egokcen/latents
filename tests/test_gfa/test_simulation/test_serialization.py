"""Test SafeTensors persistence for group factor analysis simulations."""

from dataclasses import replace
from pathlib import Path

import pytest
import torch
from safetensors import safe_open
from safetensors.torch import save_file

from latents.data import GroupLayout
from latents.gfa.simulation import (
    GFASimulationConfiguration,
    GFASimulationResult,
    load_simulation_result,
    load_simulation_recipe,
    save_simulation_result,
    save_simulation_recipe,
    simulate,
)
from latents.observation.gaussian import BayesianGaussianObservationPrior


def _make_recipe(
    *,
    sample_shape: tuple[int, ...] = (2,),
    signal_to_noise_ratio: float | torch.Tensor | None = None,
    seed: int | None = 17,
) -> tuple[GFASimulationConfiguration, BayesianGaussianObservationPrior]:
    """Construct a structured simulation recipe for persistence tests."""
    group_layout = GroupLayout((2, 1), names=("first", "second"))
    prior = BayesianGaussianObservationPrior.structured(
        group_layout,
        ard_shape=torch.tensor(
            [[2.0, torch.inf], [3.0, 4.0]],
            dtype=torch.float64,
        ),
        ard_rate=torch.tensor(
            [[1.0, 1.0], [2.0, 3.0]],
            dtype=torch.float64,
        ),
        offset_precision=torch.tensor([4.0, 5.0, 6.0], dtype=torch.float64),
        noise_precision_shape=torch.tensor(
            [7.0, 8.0, 9.0],
            dtype=torch.float64,
        ),
        noise_precision_rate=torch.tensor(
            [2.0, 3.0, 4.0],
            dtype=torch.float64,
        ),
    )
    configuration = GFASimulationConfiguration(
        n_samples=5,
        sample_shape=sample_shape,
        signal_to_noise_ratio=signal_to_noise_ratio,
        seed=seed,
    )
    return configuration, prior


def _recipe_tensors(
    prior: BayesianGaussianObservationPrior,
) -> tuple[torch.Tensor, ...]:
    """Return prior tensors in a stable comparison order."""
    return (
        prior.ard_shape,
        prior.ard_rate,
        prior.offset_precision,
        prior.noise_precision_shape,
        prior.noise_precision_rate,
        prior.loading_mask,
    )


def _simulation_tensors(result: GFASimulationResult) -> tuple[torch.Tensor, ...]:
    """Return complete sampled values in a stable comparison order."""
    return (
        result.observation_parameters.params.loading,
        result.observation_parameters.params.offset,
        result.observation_parameters.params.noise_precision,
        result.observation_parameters.ard,
        result.latent_variables,
        result.observations,
    )


def _make_result(
    *,
    seed: int | None = 17,
) -> GFASimulationResult:
    """Construct a structured, batched simulation result."""
    signal_to_noise_ratio = torch.tensor(
        [[2.0, 5.0], [3.0, 7.0]],
        dtype=torch.float64,
    )
    configuration, prior = _make_recipe(
        signal_to_noise_ratio=signal_to_noise_ratio,
        seed=seed,
    )
    return simulate(configuration, prior)


def _read_artifact(
    path: Path,
) -> tuple[dict[str, torch.Tensor], dict[str, str]]:
    """Read tensors and metadata for controlled schema mutations."""
    with safe_open(path, framework="pt", device="cpu") as file:
        metadata = file.metadata() or {}
        # SafeTensors exposes keys() but its handle is not an iterable mapping.
        tensors = {
            key: file.get_tensor(key)
            for key in file.keys()  # noqa: SIM118
        }
    return tensors, metadata


def _assert_configurations_equal(
    actual: GFASimulationConfiguration,
    expected: GFASimulationConfiguration,
) -> None:
    """Assert exact equality of simulation configuration values."""
    assert actual.n_samples == expected.n_samples
    assert actual.sample_shape == expected.sample_shape
    assert actual.seed == expected.seed
    if isinstance(expected.signal_to_noise_ratio, torch.Tensor):
        assert isinstance(actual.signal_to_noise_ratio, torch.Tensor)
        torch.testing.assert_close(
            actual.signal_to_noise_ratio,
            expected.signal_to_noise_ratio,
            rtol=0,
            atol=0,
        )
    else:
        assert actual.signal_to_noise_ratio == expected.signal_to_noise_ratio


class TestGFASimulationRecipeSerialization:
    """Tests for versioned simulation-recipe files."""

    @pytest.mark.parametrize(
        "signal_to_noise_ratio",
        [
            None,
            3.0,
            torch.tensor(
                [[2.0, 5.0], [3.0, 7.0]],
                dtype=torch.float64,
            ),
        ],
    )
    def test_round_trips_recipe(
        self,
        tmp_path: Path,
        signal_to_noise_ratio: float | torch.Tensor | None,
    ) -> None:
        """Every signal-to-noise ratio form retains the complete recipe."""
        configuration, prior = _make_recipe(signal_to_noise_ratio=signal_to_noise_ratio)
        path = tmp_path / "recipe.safetensors"

        save_simulation_recipe(path, configuration, prior)
        loaded_configuration, loaded_prior = load_simulation_recipe(
            path,
            device=torch.device("cpu"),
        )

        _assert_configurations_equal(loaded_configuration, configuration)
        assert loaded_prior.group_layout == prior.group_layout
        for actual, expected in zip(
            _recipe_tensors(loaded_prior),
            _recipe_tensors(prior),
            strict=True,
        ):
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
            assert actual.device.type == "cpu"

    def test_round_trips_shared_noise_hyperparameters(self, tmp_path: Path) -> None:
        """One tensor can supply both the shape and rate of the noise prior."""
        configuration, prior = _make_recipe()
        prior = replace(prior, noise_precision_rate=prior.noise_precision_shape)
        path = tmp_path / "recipe.safetensors"

        save_simulation_recipe(path, configuration, prior)
        _, loaded_prior = load_simulation_recipe(path)

        torch.testing.assert_close(
            _recipe_tensors(loaded_prior), _recipe_tensors(prior), rtol=0, atol=0
        )

    def test_loaded_recipe_regenerates_complete_simulation(
        self, tmp_path: Path
    ) -> None:
        """A loaded recipe reproduces every sampled value in one environment."""
        signal_to_noise_ratio = torch.tensor(
            [[2.0, 5.0], [3.0, 7.0]],
            dtype=torch.float64,
        )
        configuration, prior = _make_recipe(signal_to_noise_ratio=signal_to_noise_ratio)
        expected = simulate(configuration, prior)
        path = tmp_path / "recipe.safetensors"

        save_simulation_recipe(path, configuration, prior)
        loaded_configuration, loaded_prior = load_simulation_recipe(path)
        actual = simulate(loaded_configuration, loaded_prior)

        for actual_tensor, expected_tensor in zip(
            _simulation_tensors(actual),
            _simulation_tensors(expected),
            strict=True,
        ):
            torch.testing.assert_close(
                actual_tensor,
                expected_tensor,
                rtol=0,
                atol=0,
            )

    @pytest.mark.parametrize(
        "target", [1.0, torch.tensor([2.0, 5.0], dtype=torch.float64)]
    )
    def test_impossible_target_preserves_existing_recipe(
        self, tmp_path: Path, target: float | torch.Tensor
    ) -> None:
        """A positive target for a fully masked group cannot replace a valid recipe."""
        configuration, prior = _make_recipe(signal_to_noise_ratio=target)
        path = tmp_path / "recipe.safetensors"
        save_simulation_recipe(path, configuration, prior)
        original = path.read_bytes()

        masked_prior = replace(
            prior, loading_mask=torch.tensor([[True, False], [False, False]])
        )
        with pytest.raises(ValueError, match="at least one active loading"):
            save_simulation_recipe(path, configuration, masked_prior)

        assert path.read_bytes() == original

    def test_round_trips_fully_masked_group_without_target(
        self, tmp_path: Path
    ) -> None:
        """A recipe can retain a noise-only group when no target is set."""
        configuration, prior = _make_recipe(signal_to_noise_ratio=None)
        prior = replace(
            prior, loading_mask=torch.tensor([[True, False], [False, False]])
        )
        path = tmp_path / "recipe.safetensors"

        save_simulation_recipe(path, configuration, prior)
        loaded_configuration, loaded_prior = load_simulation_recipe(path)

        assert loaded_configuration.signal_to_noise_ratio is None
        assert torch.equal(loaded_prior.loading_mask, prior.loading_mask)

    def test_requires_seed(self, tmp_path: Path) -> None:
        """A recipe requires the seed needed to regenerate its random stream."""
        configuration, prior = _make_recipe(seed=None)

        with pytest.raises(ValueError, match="requires a configured seed"):
            save_simulation_recipe(
                tmp_path / "recipe.safetensors",
                configuration,
                prior,
            )

    @pytest.mark.parametrize(
        ("signal_to_noise_ratio", "message"),
        [
            (torch.ones(3, dtype=torch.float64), "final dimension n_groups"),
            (torch.ones(2, dtype=torch.float32), "identical dtypes"),
            (torch.ones(2, dtype=torch.float64, device="meta"), "same device"),
        ],
    )
    def test_rejects_signal_to_noise_ratio_incompatible_with_prior(
        self,
        tmp_path: Path,
        signal_to_noise_ratio: torch.Tensor,
        message: str,
    ) -> None:
        """Saving rejects tensor ratios incompatible with the generating prior."""
        configuration, prior = _make_recipe(signal_to_noise_ratio=signal_to_noise_ratio)

        with pytest.raises(ValueError, match=message):
            save_simulation_recipe(
                tmp_path / "recipe.safetensors",
                configuration,
                prior,
            )


class TestGFASimulationRecipeSerializationValidation:
    """Tests for simulation-recipe schema validation."""

    def test_rejects_positive_target_for_fully_masked_group(
        self, tmp_path: Path
    ) -> None:
        """Loading rejects a stored recipe whose target cannot be achieved."""
        configuration, prior = _make_recipe(signal_to_noise_ratio=1.0)
        path = tmp_path / "recipe.safetensors"
        save_simulation_recipe(path, configuration, prior)
        tensors, metadata = _read_artifact(path)
        tensors["prior.loading_mask"] = torch.tensor([[True, False], [False, False]])
        save_file(tensors, path, metadata=metadata)

        with pytest.raises(ValueError, match="at least one active loading"):
            load_simulation_recipe(path)

    @pytest.mark.parametrize(
        ("metadata_key", "value", "message"),
        [
            ("format", "latents.gfa.model", "not a Latents GFA simulation recipe"),
            ("schema_version", "2", "schema version"),
            ("signal_to_noise_ratio_kind", "array", "ratio kind is invalid"),
        ],
    )
    def test_rejects_invalid_metadata(
        self,
        tmp_path: Path,
        metadata_key: str,
        value: str,
        message: str,
    ) -> None:
        """Loading rejects incompatible required metadata."""
        configuration, prior = _make_recipe()
        path = tmp_path / "recipe.safetensors"
        save_simulation_recipe(path, configuration, prior)
        tensors, metadata = _read_artifact(path)
        metadata[metadata_key] = value
        save_file(tensors, path, metadata=metadata)

        with pytest.raises(ValueError, match=message):
            load_simulation_recipe(path)

    def test_rejects_missing_metadata(self, tmp_path: Path) -> None:
        """Loading rejects a recipe missing required configuration metadata."""
        configuration, prior = _make_recipe()
        path = tmp_path / "recipe.safetensors"
        save_simulation_recipe(path, configuration, prior)
        tensors, metadata = _read_artifact(path)
        del metadata["sample_shape"]
        save_file(tensors, path, metadata=metadata)

        with pytest.raises(ValueError, match="missing"):
            load_simulation_recipe(path)

    def test_rejects_missing_float_signal_to_noise_ratio(self, tmp_path: Path) -> None:
        """A float ratio kind requires its corresponding metadata value."""
        configuration, prior = _make_recipe(signal_to_noise_ratio=3.0)
        path = tmp_path / "recipe.safetensors"
        save_simulation_recipe(path, configuration, prior)
        tensors, metadata = _read_artifact(path)
        del metadata["signal_to_noise_ratio"]
        save_file(tensors, path, metadata=metadata)

        with pytest.raises(ValueError, match="float signal-to-noise ratio is missing"):
            load_simulation_recipe(path)

    @pytest.mark.parametrize(
        ("metadata_key", "value"),
        [("sample_shape", "3"), ("n_samples", "many")],
    )
    def test_rejects_malformed_configuration_metadata(
        self,
        tmp_path: Path,
        metadata_key: str,
        value: str,
    ) -> None:
        """Loading rejects values that cannot construct a configuration."""
        configuration, prior = _make_recipe()
        path = tmp_path / "recipe.safetensors"
        save_simulation_recipe(path, configuration, prior)
        tensors, metadata = _read_artifact(path)
        metadata[metadata_key] = value
        save_file(tensors, path, metadata=metadata)

        with pytest.raises(ValueError, match="configuration metadata is invalid"):
            load_simulation_recipe(path)

    def test_rejects_missing_tensor(self, tmp_path: Path) -> None:
        """Loading rejects an incomplete prior tensor schema."""
        configuration, prior = _make_recipe()
        path = tmp_path / "recipe.safetensors"
        save_simulation_recipe(path, configuration, prior)
        tensors, metadata = _read_artifact(path)
        del tensors["prior.ard_shape"]
        save_file(tensors, path, metadata=metadata)

        with pytest.raises(ValueError, match="missing"):
            load_simulation_recipe(path)

    def test_rejects_unexpected_tensor(self, tmp_path: Path) -> None:
        """Loading rejects tensor state unsupported by the schema version."""
        configuration, prior = _make_recipe()
        path = tmp_path / "recipe.safetensors"
        save_simulation_recipe(path, configuration, prior)
        tensors, metadata = _read_artifact(path)
        tensors["unsupported"] = torch.ones(1)
        save_file(tensors, path, metadata=metadata)

        with pytest.raises(ValueError, match="unexpected"):
            load_simulation_recipe(path)

    def test_rejects_invalid_device(self, tmp_path: Path) -> None:
        """Loading reports an invalid device before opening the file."""
        with pytest.raises(ValueError, match="valid PyTorch device"):
            load_simulation_recipe(
                tmp_path / "missing.safetensors",
                device="invalid",
            )


class TestGFASimulationResultSerialization:
    """Tests for complete versioned simulation-result files."""

    def test_round_trips_complete_result(self, tmp_path: Path) -> None:
        """A structured, batched result retains all configuration and values."""
        expected = _make_result()
        path = tmp_path / "result.safetensors"

        save_simulation_result(path, expected)
        actual = load_simulation_result(path, device=torch.device("cpu"))

        _assert_configurations_equal(actual.configuration, expected.configuration)
        assert actual.prior.group_layout == expected.prior.group_layout
        for actual_tensor, expected_tensor in zip(
            _recipe_tensors(actual.prior),
            _recipe_tensors(expected.prior),
            strict=True,
        ):
            torch.testing.assert_close(actual_tensor, expected_tensor, rtol=0, atol=0)
            assert actual_tensor.device.type == "cpu"
        for actual_tensor, expected_tensor in zip(
            _simulation_tensors(actual),
            _simulation_tensors(expected),
            strict=True,
        ):
            torch.testing.assert_close(actual_tensor, expected_tensor, rtol=0, atol=0)
            assert actual_tensor.device.type == "cpu"

    def test_round_trips_overlapping_prior_tensors(self, tmp_path: Path) -> None:
        """Overlapping slices retain their distinct values in a saved result."""
        configuration, prior = _make_recipe()
        # The two views start at different elements of the same allocation.
        values = torch.tensor([2.0, 3.0, 4.0, 5.0], dtype=torch.float64)
        prior = replace(
            prior, noise_precision_shape=values[:-1], noise_precision_rate=values[1:]
        )
        expected = simulate(configuration, prior)
        path = tmp_path / "result.safetensors"

        save_simulation_result(path, expected)
        actual = load_simulation_result(path)

        torch.testing.assert_close(
            _recipe_tensors(actual.prior), _recipe_tensors(prior), rtol=0, atol=0
        )
        torch.testing.assert_close(
            _simulation_tensors(actual), _simulation_tensors(expected), rtol=0, atol=0
        )

    def test_round_trips_result_without_seed(self, tmp_path: Path) -> None:
        """Complete results do not require a seed for later regeneration."""
        expected = _make_result(seed=None)
        path = tmp_path / "result.safetensors"

        save_simulation_result(path, expected)
        actual = load_simulation_result(path)

        assert actual.configuration.seed is None
        for actual_tensor, expected_tensor in zip(
            _simulation_tensors(actual),
            _simulation_tensors(expected),
            strict=True,
        ):
            torch.testing.assert_close(actual_tensor, expected_tensor, rtol=0, atol=0)

    def test_loaded_result_has_no_autograd_history(self, tmp_path: Path) -> None:
        """Persistence ends the graph of a reparameterized simulation."""
        configuration, prior = _make_recipe(
            signal_to_noise_ratio=None,
            seed=17,
        )
        prior.ard_rate.requires_grad_()
        expected = simulate(configuration, prior, reparameterized=True)
        assert expected.observation_parameters.params.loading.requires_grad
        path = tmp_path / "result.safetensors"

        save_simulation_result(path, expected)
        actual = load_simulation_result(path)

        assert not any(tensor.requires_grad for tensor in _recipe_tensors(actual.prior))
        assert not any(tensor.requires_grad for tensor in _simulation_tensors(actual))

    def test_rejects_non_result(self, tmp_path: Path) -> None:
        """Saving requires the typed complete simulation contract."""
        with pytest.raises(TypeError, match="GFASimulationResult"):
            save_simulation_result(tmp_path / "result.safetensors", object())


class TestGFASimulationResultSerializationValidation:
    """Tests for simulation-result schema validation."""

    def test_rejects_recipe_file(self, tmp_path: Path) -> None:
        """The result loader does not reinterpret a recipe as a result."""
        configuration, prior = _make_recipe()
        path = tmp_path / "recipe.safetensors"
        save_simulation_recipe(path, configuration, prior)

        with pytest.raises(ValueError, match="not a Latents GFA simulation result"):
            load_simulation_result(path)

    def test_rejects_unsupported_schema_version(self, tmp_path: Path) -> None:
        """Loading rejects a result written under an unsupported schema."""
        result = _make_result()
        path = tmp_path / "result.safetensors"
        save_simulation_result(path, result)
        tensors, metadata = _read_artifact(path)
        metadata["schema_version"] = "2"
        save_file(tensors, path, metadata=metadata)

        with pytest.raises(ValueError, match="schema version"):
            load_simulation_result(path)

    def test_rejects_missing_metadata(self, tmp_path: Path) -> None:
        """Loading rejects a result missing required configuration metadata."""
        result = _make_result()
        path = tmp_path / "result.safetensors"
        save_simulation_result(path, result)
        tensors, metadata = _read_artifact(path)
        del metadata["sample_shape"]
        save_file(tensors, path, metadata=metadata)

        with pytest.raises(ValueError, match="missing"):
            load_simulation_result(path)

    def test_rejects_missing_tensor(self, tmp_path: Path) -> None:
        """Loading rejects a result missing a realized simulation tensor."""
        result = _make_result()
        path = tmp_path / "result.safetensors"
        save_simulation_result(path, result)
        tensors, metadata = _read_artifact(path)
        del tensors["sample.observations"]
        save_file(tensors, path, metadata=metadata)

        with pytest.raises(ValueError, match="missing"):
            load_simulation_result(path)

    def test_rejects_unexpected_tensor(self, tmp_path: Path) -> None:
        """Loading rejects result tensors unsupported by the schema version."""
        result = _make_result()
        path = tmp_path / "result.safetensors"
        save_simulation_result(path, result)
        tensors, metadata = _read_artifact(path)
        tensors["unsupported"] = torch.ones(1)
        save_file(tensors, path, metadata=metadata)

        with pytest.raises(ValueError, match="unexpected"):
            load_simulation_result(path)

    def test_rejects_invalid_device(self, tmp_path: Path) -> None:
        """Loading reports an invalid device before opening the result file."""
        with pytest.raises(ValueError, match="valid PyTorch device"):
            load_simulation_result(
                tmp_path / "missing.safetensors",
                device="invalid",
            )
