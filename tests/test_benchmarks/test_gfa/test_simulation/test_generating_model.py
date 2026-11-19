"""Tests for GFA benchmark generating models."""

import pytest
import torch

from benchmarks.gfa.design import DimensionalityCondition, RecoveryCondition
from benchmarks.gfa.simulation import (
    GeneratingModel,
    adjust_unitwise_signal_to_noise_ratio,
    generating_shared_variance_fraction,
    sample_generating_model,
)
from latents.observation.gaussian import (
    BayesianGaussianObservationSample,
    GaussianObservationParams,
)


def _recovery_condition() -> RecoveryCondition:
    """Construct one compact recovery condition for simulation tests."""
    return RecoveryCondition(
        sweep="n_samples",
        value_index=0,
        n_samples=12,
        group_dims=(3, 3),
        generating_latent_dim=2,
        signal_to_noise_ratio=1.5,
    )


def _sample_generating_model(
    *,
    seed: int = 0,
    dtype: torch.dtype = torch.float64,
) -> GeneratingModel:
    """Sample a compact generating model with a local random stream."""
    return sample_generating_model(
        _recovery_condition(),
        generator=torch.Generator().manual_seed(seed),
        dtype=dtype,
    )


class TestGeneratingModel:
    """Tests for generating-parameter construction and SNR control."""

    @pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
    def test_samples_expected_shapes_dtype_and_device(
        self,
        dtype: torch.dtype,
    ) -> None:
        """A condition determines all parameter dimensions and tensor options."""
        generating_model = _sample_generating_model(dtype=dtype)
        prior = generating_model.prior
        parameters = generating_model.parameters

        assert prior.group_layout.dims == (3, 3)
        assert prior.latent_dim == 2
        assert prior.ard_shape.shape == (2, 2)
        assert parameters.params.loading.shape == (6, 2)
        assert parameters.params.offset.shape == (6,)
        assert parameters.params.noise_precision.shape == (6,)
        assert parameters.ard.shape == (2, 2)
        assert parameters.params.loading.dtype == dtype
        assert parameters.params.loading.device.type == "cpu"

    def test_constructs_concentrated_benchmark_prior(self) -> None:
        """The benchmark prior uses the intended fixed hyperparameters."""
        prior = _sample_generating_model().prior

        torch.testing.assert_close(
            prior.ard_shape,
            torch.full_like(prior.ard_shape, 100.0),
        )
        torch.testing.assert_close(
            prior.ard_rate,
            torch.full_like(prior.ard_rate, 100.0),
        )
        torch.testing.assert_close(
            prior.offset_precision,
            torch.ones_like(prior.offset_precision),
        )
        torch.testing.assert_close(
            prior.noise_precision_shape,
            torch.ones_like(prior.noise_precision_shape),
        )
        torch.testing.assert_close(
            prior.noise_precision_rate,
            torch.ones_like(prior.noise_precision_rate),
        )
        assert torch.all(prior.loading_mask)

    def test_accepts_dimensionality_condition(self) -> None:
        """Both benchmark study condition types use the same simulation path."""
        condition = DimensionalityCondition(
            sample_count_index=0,
            signal_to_noise_ratio_index=0,
            n_samples=100,
            signal_to_noise_ratio=2.0,
            group_dims=(5,),
            generating_latent_dim=3,
            fitted_latent_dim=6,
        )

        actual = sample_generating_model(
            condition,
            generator=torch.Generator().manual_seed(0),
        )

        assert actual.parameters.params.loading.shape == (5, 3)

    def test_explicit_generator_reproduces_parameters(self) -> None:
        """Recreating the parameter stream reproduces the generating model."""
        first = _sample_generating_model(seed=17)
        second = _sample_generating_model(seed=17)

        torch.testing.assert_close(
            first.parameters.params.loading,
            second.parameters.params.loading,
            rtol=0,
            atol=0,
        )
        torch.testing.assert_close(
            first.parameters.params.offset,
            second.parameters.params.offset,
            rtol=0,
            atol=0,
        )
        torch.testing.assert_close(
            first.parameters.params.noise_precision,
            second.parameters.params.noise_precision,
            rtol=0,
            atol=0,
        )
        torch.testing.assert_close(
            first.parameters.ard,
            second.parameters.ard,
            rtol=0,
            atol=0,
        )

    def test_adjustment_preserves_non_noise_parameters(self) -> None:
        """SNR control changes only the observation-noise precisions."""
        generating_model = _sample_generating_model()
        prior_draw = generating_model.prior.sample(
            generator=torch.Generator().manual_seed(10)
        )

        adjusted = adjust_unitwise_signal_to_noise_ratio(prior_draw, 2.0)

        torch.testing.assert_close(
            adjusted.params.loading,
            prior_draw.params.loading,
        )
        torch.testing.assert_close(adjusted.params.offset, prior_draw.params.offset)
        torch.testing.assert_close(adjusted.ard, prior_draw.ard)
        assert torch.equal(adjusted.loading_mask, prior_draw.loading_mask)

    def test_adjustment_reaches_unitwise_and_groupwise_targets(self) -> None:
        """Equal unitwise SNRs imply the requested aggregate SNR in each group."""
        generating_model = _sample_generating_model()
        parameters = generating_model.parameters
        target = _recovery_condition().signal_to_noise_ratio
        signal_variance = parameters.params.loading.square().sum(dim=-1)
        noise_variance = parameters.params.noise_precision.reciprocal()

        unitwise_signal_to_noise_ratio = signal_variance / noise_variance
        torch.testing.assert_close(
            unitwise_signal_to_noise_ratio,
            torch.full_like(unitwise_signal_to_noise_ratio, target),
        )

        # Summing signal and noise variances within each group preserves the
        # common unitwise ratio.
        signal_by_group = parameters.group_layout.split(signal_variance)
        noise_by_group = parameters.group_layout.split(noise_variance)
        groupwise_signal_to_noise_ratio = torch.stack(
            tuple(
                group_signal.sum() / group_noise.sum()
                for group_signal, group_noise in zip(
                    signal_by_group,
                    noise_by_group,
                    strict=True,
                )
            )
        )
        torch.testing.assert_close(
            groupwise_signal_to_noise_ratio,
            torch.full_like(groupwise_signal_to_noise_ratio, target),
        )

    def test_rejects_zero_loading_energy(self) -> None:
        """Unitwise SNR is undefined when an observation has no latent signal."""
        parameters = _sample_generating_model().parameters
        loading = parameters.params.loading.clone()
        loading[0] = 0
        zero_energy_sample = BayesianGaussianObservationSample(
            group_layout=parameters.group_layout,
            params=GaussianObservationParams(
                loading=loading,
                offset=parameters.params.offset,
                noise_precision=parameters.params.noise_precision,
            ),
            ard=parameters.ard,
            loading_mask=parameters.loading_mask,
        )

        with pytest.raises(ValueError, match="positive loading energy"):
            adjust_unitwise_signal_to_noise_ratio(zero_energy_sample, 1.0)


def test_generating_shared_variance_fraction() -> None:
    """Shared-variance fractions normalize loading energy within each group."""
    generating_model = _sample_generating_model()
    loading = generating_model.parameters.params.loading
    expected = torch.stack(
        tuple(
            group_loading.square().sum(dim=0)
            for group_loading in torch.split(loading, (3, 3), dim=0)
        )
    )
    expected = expected / expected.sum(dim=-1, keepdim=True)

    actual = generating_shared_variance_fraction(generating_model)

    assert actual.shape == (2, 2)
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(
        actual.sum(dim=-1),
        torch.ones_like(actual[:, 0]),
    )
