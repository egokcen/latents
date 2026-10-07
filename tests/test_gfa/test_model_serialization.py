"""Test Group Factor Analysis model persistence."""

from dataclasses import replace
from pathlib import Path

import pytest
import torch
from safetensors import safe_open
from safetensors.torch import save_file

from latents.data import GroupLayout
from latents.gfa._model import GFAModel
from latents.gfa.fitting.initialization import initialize_gfa_variational_state
from latents.observation.gaussian import (
    BayesianGaussianObservationPosterior,
    BayesianGaussianObservationPrior,
)


def _make_observations() -> torch.Tensor:
    """Construct nonconstant feature-last observations."""
    return torch.tensor(
        [
            [1.0, 2.0, -1.0],
            [-1.0, 1.0, 2.0],
            [2.0, -2.0, 1.0],
            [0.0, 3.0, -2.0],
        ],
        dtype=torch.float64,
    )


def _make_prior(*, ard_rate: float = 1.0) -> BayesianGaussianObservationPrior:
    """Construct a named, structurally masked prior."""
    prior = BayesianGaussianObservationPrior.homogeneous(
        GroupLayout((2, 1), names=("motor", "visual")),
        2,
        ard_shape=1.0,
        ard_rate=ard_rate,
        offset_precision=2.0,
        noise_precision_shape=1.0,
        noise_precision_rate=1.0,
        dtype=torch.float64,
    )
    return replace(
        prior,
        loading_mask=torch.tensor([[True, False], [True, True]]),
    )


def _make_fitted_model(
    seed: int = 7,
    *,
    ard_rate: float = 1.0,
) -> GFAModel:
    """Construct a model with deterministic observation-posterior buffers."""
    prior = _make_prior(ard_rate=ard_rate)
    observations = _make_observations()
    variational_state = initialize_gfa_variational_state(
        observations,
        prior,
        generator=torch.Generator().manual_seed(seed),
    )
    model = GFAModel.from_prior(prior)
    model._set_observation_posterior(variational_state.observation_posterior)
    return model


def _prior_tensors(
    prior: BayesianGaussianObservationPrior,
) -> tuple[torch.Tensor, ...]:
    """Collect prior tensors for round-trip comparisons."""
    return (
        prior.ard_shape,
        prior.ard_rate,
        prior.offset_precision,
        prior.noise_precision_shape,
        prior.noise_precision_rate,
        prior.loading_mask,
    )


def _posterior_tensors(
    posterior: BayesianGaussianObservationPosterior,
) -> tuple[torch.Tensor, ...]:
    """Collect observation-posterior tensors for round-trip comparisons."""
    return (
        posterior.loading.mean,
        posterior.loading.covariance_factor,
        posterior.loading.loading_mask,
        posterior.ard.shape,
        posterior.ard.rate,
        posterior.offset.mean,
        posterior.offset.std,
        posterior.noise_precision.shape,
        posterior.noise_precision.rate,
    )


def _assert_tensors_equal(
    actual: tuple[torch.Tensor, ...],
    expected: tuple[torch.Tensor, ...],
) -> None:
    """Assert exact equality across corresponding serialized tensors."""
    for actual_tensor, expected_tensor in zip(actual, expected, strict=True):
        torch.testing.assert_close(actual_tensor, expected_tensor, rtol=0, atol=0)


def _reject_replacement(_source: str | Path, _destination: str | Path) -> None:
    """Simulate an operating-system failure during atomic replacement."""
    msg = "replacement failure"
    raise OSError(msg)


class TestGFAModelSerialization:
    """Tests for versioned SafeTensors model files."""

    def test_round_trips_fitted_model_and_inference(self, tmp_path) -> None:
        """A fitted model retains topology, tensors, and inference behavior."""
        model = _make_fitted_model()
        path = tmp_path / "model.safetensors"

        model.save(path)
        loaded = GFAModel.load(path, device="cpu")

        assert loaded.is_fitted
        assert loaded.group_layout == model.group_layout
        assert loaded.dtype == model.dtype
        assert loaded.device == torch.device("cpu")
        _assert_tensors_equal(_prior_tensors(loaded.prior), _prior_tensors(model.prior))
        _assert_tensors_equal(
            _posterior_tensors(loaded.observation_posterior),
            _posterior_tensors(model.observation_posterior),
        )
        torch.testing.assert_close(
            loaded(_make_observations()),
            model(_make_observations()),
            rtol=0,
            atol=0,
        )

    def test_round_trips_unfitted_model(self, tmp_path) -> None:
        """An unfitted model retains its complete prior and lifecycle state."""
        model = GFAModel.from_prior(_make_prior())
        path = tmp_path / "model.safetensors"

        model.save(path)
        loaded = GFAModel.load(path)

        assert not loaded.is_fitted
        assert loaded.group_layout == model.group_layout
        _assert_tensors_equal(_prior_tensors(loaded.prior), _prior_tensors(model.prior))

    def test_omits_data_specific_and_solver_outputs(self, tmp_path) -> None:
        """A model file contains no training-data or solver execution state."""
        path = tmp_path / "model.safetensors"
        _make_fitted_model().save(path)

        with safe_open(path, framework="pt", device="cpu") as file:
            keys = tuple(file.keys())

        excluded_terms = ("training", "history", "status", "solver", "variational")
        assert all(term not in key for key in keys for term in excluded_terms)

    def test_replaces_existing_model(self, tmp_path: Path) -> None:
        """A later save atomically replaces the previous model file."""
        path = tmp_path / "model.safetensors"
        first = _make_fitted_model(seed=7)
        second = _make_fitted_model(seed=19)
        first.save(path)

        second.save(path)

        loaded = GFAModel.load(path)
        _assert_tensors_equal(
            _posterior_tensors(loaded.observation_posterior),
            _posterior_tensors(second.observation_posterior),
        )
        # Exact directory contents also detect a temporary file left by saving.
        assert set(tmp_path.iterdir()) == {path}

    def test_preserves_existing_model_when_replacement_fails(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """A failure before replacement leaves the previous model readable."""
        path = tmp_path / "model.safetensors"
        original = _make_fitted_model(seed=7)
        original.save(path)
        monkeypatch.setattr(
            "latents._internal.serialization.os.replace",
            _reject_replacement,
        )

        with pytest.raises(OSError, match="replacement failure"):
            _make_fitted_model(seed=19).save(path)

        loaded = GFAModel.load(path)
        _assert_tensors_equal(
            _posterior_tensors(loaded.observation_posterior),
            _posterior_tensors(original.observation_posterior),
        )
        # The failed save must remove its temporary file without touching the original.
        assert set(tmp_path.iterdir()) == {path}

    def test_raw_state_dict_round_trip_for_fitted_models(self) -> None:
        """Standard state loading works when fitted topology already exists."""
        source = _make_fitted_model(seed=7)
        destination = _make_fitted_model(seed=19, ard_rate=2.0)
        assert not torch.equal(
            destination.observation_posterior.loading.mean,
            source.observation_posterior.loading.mean,
        )

        destination.load_state_dict(source.state_dict())

        _assert_tensors_equal(
            _prior_tensors(destination.prior),
            _prior_tensors(source.prior),
        )
        _assert_tensors_equal(
            _posterior_tensors(destination.observation_posterior),
            _posterior_tensors(source.observation_posterior),
        )


class TestGFAModelSerializationValidation:
    """Tests for model-file schema validation."""

    def test_rejects_unsupported_schema_version(self, tmp_path) -> None:
        """Loading rejects model files from an unknown schema version."""
        path = tmp_path / "model.safetensors"
        save_file(
            {"placeholder": torch.ones(1)},
            path,
            metadata={
                "format": "latents.gfa.model",
                "schema_version": "2",
                "group_dims": "[1]",
                "group_names": "null",
                "is_fitted": "false",
            },
        )

        with pytest.raises(ValueError, match="schema version"):
            GFAModel.load(path)

    def test_rejects_missing_model_tensors(self, tmp_path) -> None:
        """Loading rejects an incomplete tensor schema."""
        path = tmp_path / "model.safetensors"
        save_file(
            {"prior.ard_shape": torch.ones(1, 1)},
            path,
            metadata={
                "format": "latents.gfa.model",
                "schema_version": "1",
                "group_dims": "[1]",
                "group_names": "null",
                "is_fitted": "false",
            },
        )

        with pytest.raises(ValueError, match="missing"):
            GFAModel.load(path)

    def test_rejects_unexpected_model_tensors(self, tmp_path) -> None:
        """Loading rejects tensor keys unsupported by the schema version."""
        path = tmp_path / "model.safetensors"
        GFAModel.from_prior(_make_prior()).save(path)
        with safe_open(path, framework="pt", device="cpu") as file:
            metadata = file.metadata()
            tensor_keys = file.keys()
            tensors = {key: file.get_tensor(key) for key in tensor_keys}
        tensors["unsupported"] = torch.ones(1)
        save_file(tensors, path, metadata=metadata)

        with pytest.raises(ValueError, match="unexpected"):
            GFAModel.load(path)

    def test_rejects_invalid_device(self, tmp_path) -> None:
        """Loading reports an invalid device before opening the file."""
        with pytest.raises(ValueError, match="valid PyTorch device"):
            GFAModel.load(tmp_path / "missing.safetensors", device="invalid")
