"""Test the Group Factor Analysis checkpoint callback."""

from pathlib import Path

import pytest
import torch

from latents.data import GroupLayout
from latents.gfa.callbacks import GFACAVICallback, GFACAVICallbackContext
from latents.gfa.callbacks.checkpoint import CheckpointCallback
from latents.gfa.fitting.checkpoint import GFACAVICheckpoint
from latents.gfa.fitting.solvers import CAVI, GFACAVISolverState
from latents.gfa.fitting.variational import GFAVariationalState
from latents.observation.gaussian import BayesianGaussianObservationPrior


def _make_observations() -> torch.Tensor:
    """Construct nonconstant feature-last observations."""
    return torch.tensor(
        [[1.0, 2.0, -1.0], [-1.0, 1.0, 2.0], [2.0, -2.0, 1.0], [0.0, 3.0, -2.0]],
        dtype=torch.float64,
    )


def _make_prior() -> BayesianGaussianObservationPrior:
    """Construct a homogeneous prior for a small overcomplete problem."""
    return BayesianGaussianObservationPrior.homogeneous(
        GroupLayout((2, 1)),
        4,
        ard_shape=1.0,
        ard_rate=1.0,
        offset_precision=2.0,
        noise_precision_shape=1.0,
        noise_precision_rate=1.0,
        dtype=torch.float64,
    )


def _make_generator(seed: int = 7) -> torch.Generator:
    """Construct an independently seeded generator."""
    return torch.Generator().manual_seed(seed)


def _variational_tensors(
    variational_state: GFAVariationalState,
) -> tuple[torch.Tensor, ...]:
    """Collect posterior tensors for checkpoint comparisons."""
    observation_posterior = variational_state.observation_posterior
    latent_posterior = variational_state.latent_posterior
    return (
        observation_posterior.loading.mean,
        observation_posterior.loading.covariance_factor,
        observation_posterior.ard.shape,
        observation_posterior.ard.rate,
        observation_posterior.offset.mean,
        observation_posterior.offset.std,
        observation_posterior.noise_precision.shape,
        observation_posterior.noise_precision.rate,
        latent_posterior.mean,
        latent_posterior.covariance_cholesky,
    )


def _assert_solver_states_equal(
    actual: GFACAVISolverState, expected: GFACAVISolverState
) -> None:
    """Assert exact equality of persisted solver-state values."""
    assert actual.status == expected.status
    assert actual.configuration == expected.configuration
    assert actual.convergence_baseline == expected.convergence_baseline
    torch.testing.assert_close(
        actual.history.elbo, expected.history.elbo, rtol=0, atol=0
    )
    torch.testing.assert_close(
        actual.minimum_private_variance,
        expected.minimum_private_variance,
        rtol=0,
        atol=0,
    )
    for actual_tensor, expected_tensor in zip(
        _variational_tensors(actual.variational_state),
        _variational_tensors(expected.variational_state),
        strict=True,
    ):
        torch.testing.assert_close(actual_tensor, expected_tensor, rtol=0, atol=0)


class _StartContextRecorder(GFACAVICallback):
    """Retain the context from the start of fitting."""

    def __init__(self) -> None:
        self.context: GFACAVICallbackContext | None = None

    def on_fit_start(self, context: GFACAVICallbackContext) -> None:
        """Retain the starting context."""
        self.context = context


class _InterruptAfterFirstIteration(GFACAVICallback):
    """Simulate a keyboard interrupt after one complete iteration."""

    def on_iteration_end(self, context: GFACAVICallbackContext) -> None:
        """Interrupt after the first iteration becomes available."""
        if context.solver_state.status.completed_iterations == 1:
            raise KeyboardInterrupt


class TestCheckpointCallbackSaving:
    """Tests for checkpoint contents and filename conventions."""

    def test_creates_missing_directory(self, tmp_path: Path) -> None:
        """Construction creates the requested checkpoint directory."""
        directory = tmp_path / "nested" / "checkpoints"

        CheckpointCallback(directory)

        assert directory.is_dir()

    def test_saves_start_context_with_fresh_filename(self, tmp_path: Path) -> None:
        """A fresh fit saves iteration zero and its complete solver state."""
        observations = _make_observations()
        prior = _make_prior()
        callback = CheckpointCallback(
            tmp_path,
            every_n_iterations=0,
            save_at_end=False,
            save_on_interrupt=False,
        )
        recorder = _StartContextRecorder()

        CAVI(max_iterations=1).solve(
            observations,
            prior,
            generator=_make_generator(),
            callbacks=(callback, recorder),
        )

        path = tmp_path / "checkpoint_start_iteration_00000000.safetensors"
        assert path.is_file()
        assert recorder.context is not None
        saved = GFACAVICheckpoint.load(path)
        _assert_solver_states_equal(saved.solver_state, recorder.context.solver_state)

    def test_names_resumed_start_by_completed_iteration(self, tmp_path: Path) -> None:
        """A continued fit identifies its restored iteration in the filename."""
        observations = _make_observations()
        prior = _make_prior()
        partial = CAVI(max_iterations=2, relative_tolerance=0.0).solve(
            observations, prior, generator=_make_generator()
        )
        callback = CheckpointCallback(
            tmp_path,
            every_n_iterations=0,
            save_at_end=False,
            save_on_interrupt=False,
        )

        CAVI(max_iterations=3, relative_tolerance=0.0).solve(
            observations, prior, resume=partial, callbacks=(callback,)
        )

        path = tmp_path / "checkpoint_start_iteration_00000002.safetensors"
        saved = GFACAVICheckpoint.load(path)
        assert saved.solver_state.status.completed_iterations == 2
        assert saved.solver_state.status.stop_reason is None

    def test_saves_periodic_and_final_filenames(self, tmp_path: Path) -> None:
        """Periodic and final files identify their completed iterations."""
        callback = CheckpointCallback(
            tmp_path,
            every_n_iterations=2,
            save_at_start=False,
            max_periodic_checkpoints=0,
            save_on_interrupt=False,
        )

        CAVI(max_iterations=4, relative_tolerance=0.0).solve(
            _make_observations(),
            _make_prior(),
            generator=_make_generator(),
            callbacks=(callback,),
        )

        # Directory iteration order is platform-dependent, so compare names as a set.
        assert {path.name for path in tmp_path.iterdir()} == {
            "checkpoint_periodic_iteration_00000002.safetensors",
            "checkpoint_periodic_iteration_00000004.safetensors",
            "checkpoint_final_iteration_00000004.safetensors",
        }

    def test_places_user_prefix_before_checkpoint(self, tmp_path: Path) -> None:
        """A user prefix leads the self-describing checkpoint filename."""
        callback = CheckpointCallback(
            tmp_path,
            every_n_iterations=0,
            save_at_end=False,
            save_on_interrupt=False,
            prefix="experiment",
        )

        CAVI(max_iterations=1).solve(
            _make_observations(),
            _make_prior(),
            generator=_make_generator(),
            callbacks=(callback,),
        )

        assert (
            tmp_path / "experiment_checkpoint_start_iteration_00000000.safetensors"
        ).is_file()


class TestCheckpointCallbackRetention:
    """Tests for periodic-checkpoint retention."""

    def test_retains_only_latest_periodic_files(self, tmp_path: Path) -> None:
        """Retention removes older periodic files but preserves the final file."""
        callback = CheckpointCallback(
            tmp_path,
            every_n_iterations=1,
            save_at_start=False,
            max_periodic_checkpoints=2,
            save_on_interrupt=False,
        )

        CAVI(max_iterations=4, relative_tolerance=0.0).solve(
            _make_observations(),
            _make_prior(),
            generator=_make_generator(),
            callbacks=(callback,),
        )

        # Retention applies only to periodic files created during this invocation.
        # Directory iteration order is platform-dependent, so compare names as a set.
        assert {path.name for path in tmp_path.iterdir()} == {
            "checkpoint_periodic_iteration_00000003.safetensors",
            "checkpoint_periodic_iteration_00000004.safetensors",
            "checkpoint_final_iteration_00000004.safetensors",
        }


class TestCheckpointCallbackInterrupt:
    """Tests for checkpointing interrupted fits."""

    def test_saves_resumable_interrupted_checkpoint(self, tmp_path: Path) -> None:
        """Interrupt saving preserves the latest completed iteration."""
        observations = _make_observations()
        prior = _make_prior()
        callback = CheckpointCallback(
            tmp_path,
            every_n_iterations=0,
            save_at_start=False,
            save_at_end=False,
        )

        with pytest.raises(KeyboardInterrupt):
            CAVI(max_iterations=3, relative_tolerance=0.0).solve(
                observations,
                prior,
                generator=_make_generator(),
                callbacks=(_InterruptAfterFirstIteration(), callback),
            )

        path = tmp_path / "checkpoint_interrupted_iteration_00000001.safetensors"
        saved = GFACAVICheckpoint.load(path)
        assert saved.solver_state.status.stop_reason == "interrupted"
        assert saved.solver_state.status.completed_iterations == 1

        resumed = CAVI(max_iterations=3, relative_tolerance=0.0).solve(
            observations,
            saved.observation_prior,
            resume=saved.solver_state,
        )
        assert resumed.status.completed_iterations == 3
        torch.testing.assert_close(
            resumed.history.elbo[:2], saved.solver_state.history.elbo, rtol=0, atol=0
        )


class TestCheckpointCallbackValidation:
    """Tests for checkpoint callback option validation."""

    def test_rejects_negative_periodic_interval(self, tmp_path: Path) -> None:
        """The periodic interval must be nonnegative."""
        with pytest.raises(ValueError, match="every_n_iterations must be nonnegative"):
            CheckpointCallback(tmp_path, every_n_iterations=-1)

    def test_rejects_negative_retention_limit(self, tmp_path: Path) -> None:
        """The retention limit must be nonnegative."""
        with pytest.raises(
            ValueError, match="max_periodic_checkpoints must be nonnegative"
        ):
            CheckpointCallback(tmp_path, max_periodic_checkpoints=-1)

    def test_rejects_non_integer_interval(self, tmp_path: Path) -> None:
        """The periodic interval requires an integer value."""
        with pytest.raises(TypeError, match="every_n_iterations must be an integer"):
            CheckpointCallback(
                tmp_path,
                every_n_iterations=1.0,  # type: ignore[arg-type]
            )

    def test_rejects_non_boolean_save_option(self, tmp_path: Path) -> None:
        """Save switches require Boolean values."""
        with pytest.raises(TypeError, match="save_at_start must be a Boolean"):
            CheckpointCallback(tmp_path, save_at_start=1)  # type: ignore[arg-type]

    def test_rejects_non_string_prefix(self, tmp_path: Path) -> None:
        """A filename prefix requires a string value."""
        with pytest.raises(TypeError, match="prefix must be a string or None"):
            CheckpointCallback(tmp_path, prefix=1)  # type: ignore[arg-type]

    @pytest.mark.parametrize("prefix", ["", "parent/name", "parent\\name"])
    def test_rejects_unsafe_prefix(self, tmp_path: Path, prefix: str) -> None:
        """A prefix cannot be empty or introduce a directory component."""
        with pytest.raises(ValueError, match="prefix must be nonempty"):
            CheckpointCallback(tmp_path, prefix=prefix)
