"""Test group factor analysis checkpoint persistence."""

from dataclasses import replace
from pathlib import Path
from typing import Literal

import pytest
import torch
from safetensors import safe_open
from safetensors.torch import save_file

from latents.data import GroupLayout
from latents.gfa import GFAModel
from latents.gfa.fitting.checkpoint import GFACAVICheckpoint
from latents.gfa.fitting.solvers import CAVI
from latents.observation.gaussian import BayesianGaussianObservationPrior


def _make_observations(dtype: torch.dtype = torch.float64) -> torch.Tensor:
    """Construct nonconstant feature-last observations."""
    return torch.tensor(
        [[1.0, 2.0, -1.0], [-1.0, 1.0, 2.0], [2.0, -2.0, 1.0], [0.0, 3.0, -2.0]],
        dtype=dtype,
    )


def _make_prior(dtype: torch.dtype = torch.float64) -> BayesianGaussianObservationPrior:
    """Construct a named prior with one inactive loading block."""
    prior = BayesianGaussianObservationPrior.homogeneous(
        GroupLayout((2, 1), names=("motor", "visual")),
        2,
        ard_shape=1.0,
        ard_rate=1.0,
        offset_precision=2.0,
        noise_precision_shape=1.0,
        noise_precision_rate=1.0,
        dtype=dtype,
    )
    return replace(
        prior,
        loading_mask=torch.tensor([[True, False], [True, True]]),
    )


def _make_checkpoint(
    *,
    seed: int = 7,
    stop_reason: Literal["interrupted", "converged", "max_iterations"]
    | None = "max_iterations",
) -> GFACAVICheckpoint:
    """Construct a deterministic checkpoint after two coordinate cycles."""
    observations = _make_observations()
    prior = _make_prior()
    solver_state = CAVI(
        max_iterations=2,
        relative_tolerance=0.0,
        absolute_tolerance=0.0,
    ).solve(
        observations,
        prior,
        generator=torch.Generator().manual_seed(seed),
    )
    solver_state = replace(
        solver_state,
        status=replace(solver_state.status, stop_reason=stop_reason),
    )
    return GFACAVICheckpoint(
        observation_prior=prior,
        solver_state=solver_state,
    )


def _checkpoint_tensors(checkpoint: GFACAVICheckpoint) -> tuple[torch.Tensor, ...]:
    """Collect all checkpoint tensor values for exact comparison."""
    prior = checkpoint.observation_prior
    solver_state = checkpoint.solver_state
    observation_posterior = solver_state.variational_state.observation_posterior
    latent_posterior = solver_state.variational_state.latent_posterior
    return (
        prior.ard_shape,
        prior.ard_rate,
        prior.offset_precision,
        prior.noise_precision_shape,
        prior.noise_precision_rate,
        prior.loading_mask,
        observation_posterior.loading.mean,
        observation_posterior.loading.covariance_factor,
        observation_posterior.loading.loading_mask,
        observation_posterior.ard.shape,
        observation_posterior.ard.rate,
        observation_posterior.offset.mean,
        observation_posterior.offset.std,
        observation_posterior.noise_precision.shape,
        observation_posterior.noise_precision.rate,
        latent_posterior.mean,
        latent_posterior.covariance_cholesky,
        solver_state.history.elbo,
        solver_state.minimum_private_variance,
    )


def _assert_checkpoints_equal(
    actual: GFACAVICheckpoint,
    expected: GFACAVICheckpoint,
) -> None:
    """Assert exact equality of checkpoint topology, metadata, and tensors."""
    assert (
        actual.observation_prior.group_layout == expected.observation_prior.group_layout
    )
    assert actual.solver_state.status == expected.solver_state.status
    assert actual.solver_state.configuration == expected.solver_state.configuration
    assert (
        actual.solver_state.convergence_baseline
        == expected.solver_state.convergence_baseline
    )
    for actual_tensor, expected_tensor in zip(
        _checkpoint_tensors(actual),
        _checkpoint_tensors(expected),
        strict=True,
    ):
        torch.testing.assert_close(actual_tensor, expected_tensor, rtol=0, atol=0)


def _read_artifact(
    path: Path,
) -> tuple[dict[str, torch.Tensor], dict[str, str]]:
    """Read tensors and metadata for controlled schema mutations."""
    with safe_open(path, framework="pt", device="cpu") as file:
        metadata = file.metadata() or {}
        # SafeTensors exposes keys() but its file handle is not an iterable mapping.
        tensors = {
            key: file.get_tensor(key)
            for key in file.keys()  # noqa: SIM118
        }
    return tensors, metadata


def _reject_replacement(_source: str | Path, _destination: str | Path) -> None:
    """Simulate a failure after the temporary checkpoint has been written."""
    msg = "simulated replacement failure"
    raise OSError(msg)


class TestGFACAVICheckpoint:
    """Tests for the public checkpoint value object."""

    def test_preserves_prior_and_solver_state(self) -> None:
        """A checkpoint retains its two typed components."""
        source = _make_checkpoint()
        checkpoint = GFACAVICheckpoint(
            observation_prior=source.observation_prior,
            solver_state=source.solver_state,
        )

        assert checkpoint.observation_prior is source.observation_prior
        assert checkpoint.solver_state is source.solver_state

    @pytest.mark.parametrize("field", ["observation_prior", "solver_state"])
    def test_rejects_invalid_component_type(self, field: str) -> None:
        """Checkpoint components must use their prescribed public types."""
        checkpoint = _make_checkpoint()
        parameters = {
            "observation_prior": checkpoint.observation_prior,
            "solver_state": checkpoint.solver_state,
        }
        parameters[field] = object()

        with pytest.raises(TypeError, match=field):
            GFACAVICheckpoint(**parameters)  # type: ignore[arg-type]


class TestGFACAVICheckpointSerialization:
    """Tests for versioned SafeTensors checkpoint files."""

    def test_round_trips_complete_checkpoint(self, tmp_path: Path) -> None:
        """Persistence retains topology, execution metadata, and tensor values."""
        checkpoint = _make_checkpoint()
        path = tmp_path / "checkpoint.safetensors"

        checkpoint.save(path)
        loaded = GFACAVICheckpoint.load(path)

        assert loaded.solver_state.variational_state.dtype == torch.float64
        assert loaded.solver_state.variational_state.device == torch.device("cpu")
        _assert_checkpoints_equal(loaded, checkpoint)

    def test_round_trips_shared_noise_hyperparameters(self, tmp_path: Path) -> None:
        """A checkpoint retains both prior fields when they use one tensor."""
        checkpoint = _make_checkpoint()
        prior = checkpoint.observation_prior
        # Both hyperparameters are already ones, so the fitted prior is unchanged.
        prior = replace(prior, noise_precision_rate=prior.noise_precision_shape)
        checkpoint = replace(checkpoint, observation_prior=prior)
        path = tmp_path / "checkpoint.safetensors"

        checkpoint.save(path)

        _assert_checkpoints_equal(GFACAVICheckpoint.load(path), checkpoint)

    @pytest.mark.parametrize(
        "stop_reason", [None, "interrupted", "converged", "max_iterations"]
    )
    def test_round_trips_solver_status(
        self,
        tmp_path: Path,
        stop_reason: Literal["interrupted", "converged", "max_iterations"] | None,
    ) -> None:
        """Active and stopped cycle boundaries retain their stopping reason."""
        checkpoint = _make_checkpoint(stop_reason=stop_reason)
        path = tmp_path / "checkpoint.safetensors"

        checkpoint.save(path)
        loaded = GFACAVICheckpoint.load(path)

        assert loaded.solver_state.status == checkpoint.solver_state.status

    def test_round_trips_compiled_execution(self, tmp_path: Path) -> None:
        """Persistence retains the numerical execution mode."""
        checkpoint = _make_checkpoint()
        checkpoint = replace(
            checkpoint,
            solver_state=replace(
                checkpoint.solver_state,
                configuration=replace(
                    checkpoint.solver_state.configuration,
                    execution="compiled",
                ),
            ),
        )
        path = tmp_path / "checkpoint.safetensors"

        checkpoint.save(path)
        loaded = GFACAVICheckpoint.load(path)

        assert loaded.solver_state.configuration.execution == "compiled"

    def test_round_trips_noncontiguous_tensor(self, tmp_path: Path) -> None:
        """Saving normalizes a strided tensor without changing its values."""
        checkpoint = _make_checkpoint()
        history = checkpoint.solver_state.history
        # Selecting a column produces the original values with a non-unit stride.
        noncontiguous_elbo = torch.stack((history.elbo, history.elbo), dim=1)[:, 0]
        checkpoint = replace(
            checkpoint,
            solver_state=replace(
                checkpoint.solver_state,
                history=replace(history, elbo=noncontiguous_elbo),
            ),
        )
        path = tmp_path / "checkpoint.safetensors"
        assert not noncontiguous_elbo.is_contiguous()

        checkpoint.save(path)
        loaded = GFACAVICheckpoint.load(path)

        _assert_checkpoints_equal(loaded, checkpoint)
        assert not noncontiguous_elbo.is_contiguous()

    def test_preserves_latent_covariance_exactly(self, tmp_path: Path) -> None:
        """The first resumed loading update uses the same latent covariance."""
        # With eight latent variables, the matrix product that reconstructs
        # the covariance can round differently depending on memory alignment.
        observations = torch.randn(
            (128, 20), dtype=torch.float64, generator=torch.Generator().manual_seed(0)
        )
        prior = GFAModel((10, 10), latent_dim=8).prior
        solver_state = CAVI(max_iterations=3).solve(
            observations, prior, generator=torch.Generator().manual_seed(0)
        )
        path = tmp_path / "checkpoint.safetensors"
        GFACAVICheckpoint(prior, solver_state).save(path)

        loaded = GFACAVICheckpoint.load(path)

        torch.testing.assert_close(
            loaded.solver_state.variational_state.latent_posterior.covariance,
            solver_state.variational_state.latent_posterior.covariance,
            rtol=0,
            atol=0,
        )

    def test_loaded_checkpoint_continues_exact_trajectory(self, tmp_path: Path) -> None:
        """A loaded checkpoint reproduces in-memory seamless continuation."""
        checkpoint = _make_checkpoint()
        path = tmp_path / "checkpoint.safetensors"
        checkpoint.save(path)
        loaded = GFACAVICheckpoint.load(path)
        solver = CAVI(
            max_iterations=4,
            relative_tolerance=0.0,
            absolute_tolerance=0.0,
        )

        expected = solver.solve(
            _make_observations(),
            checkpoint.observation_prior,
            resume=checkpoint.solver_state,
        )
        actual = solver.solve(
            _make_observations(),
            loaded.observation_prior,
            resume=loaded.solver_state,
        )

        _assert_checkpoints_equal(
            GFACAVICheckpoint(
                observation_prior=loaded.observation_prior,
                solver_state=actual,
            ),
            GFACAVICheckpoint(
                observation_prior=checkpoint.observation_prior,
                solver_state=expected,
            ),
        )

    def test_replaces_existing_checkpoint(self, tmp_path: Path) -> None:
        """A later save atomically replaces the previous artifact."""
        path = tmp_path / "checkpoint.safetensors"
        first = _make_checkpoint(seed=7)
        second = _make_checkpoint(seed=19)
        first.save(path)

        second.save(path)

        _assert_checkpoints_equal(GFACAVICheckpoint.load(path), second)
        # Exact directory contents also detect a temporary file left by saving.
        assert set(tmp_path.iterdir()) == {path}

    def test_preserves_existing_checkpoint_when_replacement_fails(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """A failure before replacement leaves the previous artifact readable."""
        path = tmp_path / "checkpoint.safetensors"
        original = _make_checkpoint(seed=7)
        original.save(path)
        monkeypatch.setattr(
            "latents._internal.serialization.os.replace",
            _reject_replacement,
        )

        with pytest.raises(OSError, match="replacement failure"):
            _make_checkpoint(seed=19).save(path)

        _assert_checkpoints_equal(GFACAVICheckpoint.load(path), original)
        # The failed save must remove its temporary file without touching the original.
        assert set(tmp_path.iterdir()) == {path}


class TestGFACAVICheckpointSerializationValidation:
    """Tests for checkpoint-file schema validation."""

    @pytest.mark.parametrize(
        ("metadata_key", "value", "message"),
        [
            ("format", "latents.gfa.model", "not a Latents GFA CAVI checkpoint"),
            ("schema_version", "2", "schema version"),
            ("completed_iterations", "two", "metadata is invalid"),
            ("execution", "optimized", "metadata is invalid"),
        ],
    )
    def test_rejects_invalid_metadata(
        self,
        tmp_path: Path,
        metadata_key: str,
        value: str,
        message: str,
    ) -> None:
        """Loading rejects incompatible or malformed required metadata."""
        path = tmp_path / "checkpoint.safetensors"
        _make_checkpoint().save(path)
        tensors, metadata = _read_artifact(path)
        metadata[metadata_key] = value
        save_file(tensors, path, metadata=metadata)

        with pytest.raises(ValueError, match=message):
            GFACAVICheckpoint.load(path)

    def test_rejects_missing_metadata(self, tmp_path: Path) -> None:
        """Loading rejects a checkpoint missing required solver metadata."""
        path = tmp_path / "checkpoint.safetensors"
        _make_checkpoint().save(path)
        tensors, metadata = _read_artifact(path)
        del metadata["convergence_baseline"]
        save_file(tensors, path, metadata=metadata)

        with pytest.raises(ValueError, match="missing"):
            GFACAVICheckpoint.load(path)

    def test_rejects_missing_tensor(self, tmp_path: Path) -> None:
        """Loading rejects an incomplete checkpoint tensor schema."""
        path = tmp_path / "checkpoint.safetensors"
        _make_checkpoint().save(path)
        tensors, metadata = _read_artifact(path)
        del tensors["solver.history_elbo"]
        save_file(tensors, path, metadata=metadata)

        with pytest.raises(ValueError, match="missing"):
            GFACAVICheckpoint.load(path)

    def test_rejects_unexpected_tensor(self, tmp_path: Path) -> None:
        """Loading rejects tensor state unsupported by the schema version."""
        path = tmp_path / "checkpoint.safetensors"
        _make_checkpoint().save(path)
        tensors, metadata = _read_artifact(path)
        tensors["unsupported"] = torch.ones(1)
        save_file(tensors, path, metadata=metadata)

        with pytest.raises(ValueError, match="unexpected"):
            GFACAVICheckpoint.load(path)

    def test_rejects_invalid_device(self, tmp_path: Path) -> None:
        """Loading reports an invalid device before opening the file."""
        with pytest.raises(ValueError, match="valid PyTorch device"):
            GFACAVICheckpoint.load(
                tmp_path / "missing.safetensors",
                device="invalid",
            )
