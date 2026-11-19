"""Tests for GFA benchmark dataset draws."""

import torch

from benchmarks.gfa.design import RecoveryCondition
from benchmarks.gfa.simulation import (
    GeneratingModel,
    sample_dataset,
    sample_generating_model,
)
from latents.observation.gaussian import conditional_mean


def _sample_generating_model(
    *,
    dtype: torch.dtype = torch.float64,
) -> GeneratingModel:
    """Sample a compact generating model with a local random stream."""
    condition = RecoveryCondition(
        sweep="n_samples",
        value_index=0,
        n_samples=12,
        group_dims=(3, 3),
        generating_latent_dim=2,
        signal_to_noise_ratio=1.5,
    )
    return sample_generating_model(
        condition,
        generator=torch.Generator().manual_seed(0),
        dtype=dtype,
    )


class TestSampleDataset:
    """Tests for dataset draws and independent random streams."""

    def test_samples_expected_shapes_dtype_and_device(self) -> None:
        """Generated arrays follow feature-last shapes and model tensor options."""
        generating_model = _sample_generating_model(dtype=torch.float32)

        dataset = sample_dataset(
            generating_model,
            11,
            latent_generator=torch.Generator().manual_seed(1),
            noise_generator=torch.Generator().manual_seed(2),
        )

        assert dataset.latent_variables.shape == (11, 2)
        assert dataset.standardized_noise.shape == (11, 6)
        assert dataset.observations.shape == (11, 6)
        assert dataset.observations.dtype == torch.float32
        assert dataset.observations.device.type == "cpu"

    def test_observations_follow_gaussian_model(self) -> None:
        """Stored random draws reconstruct the simulated observations exactly."""
        generating_model = _sample_generating_model()
        dataset = sample_dataset(
            generating_model,
            7,
            latent_generator=torch.Generator().manual_seed(3),
            noise_generator=torch.Generator().manual_seed(4),
        )
        params = generating_model.parameters.params

        expected = conditional_mean(dataset.latent_variables, params) + (
            dataset.standardized_noise * params.noise_precision.rsqrt()
        )

        torch.testing.assert_close(dataset.observations, expected, rtol=0, atol=0)

    def test_explicit_generators_reproduce_dataset(self) -> None:
        """Recreating both random streams reproduces every stored tensor."""
        generating_model = _sample_generating_model()

        first = sample_dataset(
            generating_model,
            8,
            latent_generator=torch.Generator().manual_seed(5),
            noise_generator=torch.Generator().manual_seed(6),
        )
        second = sample_dataset(
            generating_model,
            8,
            latent_generator=torch.Generator().manual_seed(5),
            noise_generator=torch.Generator().manual_seed(6),
        )

        torch.testing.assert_close(
            first.latent_variables,
            second.latent_variables,
            rtol=0,
            atol=0,
        )
        torch.testing.assert_close(
            first.standardized_noise,
            second.standardized_noise,
            rtol=0,
            atol=0,
        )
        torch.testing.assert_close(
            first.observations,
            second.observations,
            rtol=0,
            atol=0,
        )

    def test_latent_stream_changes_only_latent_draw(self) -> None:
        """A new latent stream leaves the standardized noise unchanged."""
        generating_model = _sample_generating_model()
        first = sample_dataset(
            generating_model,
            8,
            latent_generator=torch.Generator().manual_seed(7),
            noise_generator=torch.Generator().manual_seed(9),
        )
        second = sample_dataset(
            generating_model,
            8,
            latent_generator=torch.Generator().manual_seed(8),
            noise_generator=torch.Generator().manual_seed(9),
        )

        assert not torch.equal(first.latent_variables, second.latent_variables)
        assert torch.equal(first.standardized_noise, second.standardized_noise)
        assert not torch.equal(first.observations, second.observations)

    def test_noise_stream_changes_only_standardized_noise(self) -> None:
        """A new noise stream leaves the latent-variable draw unchanged."""
        generating_model = _sample_generating_model()
        first = sample_dataset(
            generating_model,
            8,
            latent_generator=torch.Generator().manual_seed(10),
            noise_generator=torch.Generator().manual_seed(11),
        )
        second = sample_dataset(
            generating_model,
            8,
            latent_generator=torch.Generator().manual_seed(10),
            noise_generator=torch.Generator().manual_seed(12),
        )

        assert torch.equal(first.latent_variables, second.latent_variables)
        assert not torch.equal(first.standardized_noise, second.standardized_noise)
        assert not torch.equal(first.observations, second.observations)
