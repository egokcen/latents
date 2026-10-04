"""Test conditional likelihood functions for Gaussian observations."""

import pytest
import torch
import torch.nn.functional as F

from latents.observation.gaussian import (
    GaussianObservationParams,
    conditional_distribution,
    conditional_mean,
    sample_observations,
)


def _make_params(*, dtype: torch.dtype = torch.float64) -> GaussianObservationParams:
    """Construct deterministic parameters for focused likelihood tests."""
    return GaussianObservationParams(
        loading=torch.tensor(
            [
                [1.0, 0.5, -0.5],
                [-0.25, 2.0, 0.75],
                [0.5, -1.0, 1.25],
                [1.5, 0.25, -0.75],
            ],
            dtype=dtype,
        ),
        offset=torch.tensor([0.5, -1.0, 1.5, 0.0], dtype=dtype),
        noise_precision=torch.tensor([2.0, 4.0, 1.0, 0.5], dtype=dtype),
    )


def _make_batched_params(
    *, dtype: torch.dtype = torch.float64
) -> GaussianObservationParams:
    """Construct two distinct parameter realizations for batching tests."""
    params = _make_params(dtype=dtype)
    return GaussianObservationParams(
        loading=torch.stack((params.loading, 0.5 * params.loading)),
        offset=torch.stack((params.offset, params.offset + 1.0)),
        noise_precision=torch.stack(
            (params.noise_precision, 2.0 * params.noise_precision)
        ),
    )


class TestConditionalMean:
    """Tests for mapping latent variables into observation space."""

    @pytest.mark.parametrize("leading_shape", [(), (5,), (2, 4)])
    def test_matches_linear_mapping(self, leading_shape: tuple[int, ...]) -> None:
        """Conditional means support unbatched and batched latent variables."""
        params = _make_params()
        latent_variables = torch.arange(
            3 * torch.Size(leading_shape).numel(),
            dtype=torch.float64,
        ).reshape(*leading_shape, 3)

        actual = conditional_mean(latent_variables, params)
        expected = latent_variables @ params.loading.mT + params.offset

        assert actual.shape == (*leading_shape, params.observation_dim)
        torch.testing.assert_close(actual, expected)

    @pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
    def test_preserves_dtype_and_device(self, dtype: torch.dtype) -> None:
        """Conditional means preserve the shared input dtype and device."""
        params = _make_params(dtype=dtype)
        latent_variables = torch.ones(4, params.latent_dim, dtype=dtype)

        mean = conditional_mean(latent_variables, params)

        assert mean.dtype == dtype
        assert mean.device == latent_variables.device

    @pytest.mark.parametrize("data_batch_shape", [(), (5,), (3, 5)])
    def test_batched_parameters_match_independent_linear_mappings(
        self, data_batch_shape: tuple[int, ...]
    ) -> None:
        """Each parameter realization maps only its associated latent variables."""
        params = _make_batched_params()

        # `data_batch_shape` occupies the dimensions between the parameter batch
        # and final latent dimension. It may describe one data-sample axis, several
        # data axes, or no data axis when each parameter set maps one latent vector.
        latent_variables = torch.arange(
            2 * torch.Size(data_batch_shape).numel() * params.latent_dim,
            dtype=torch.float64,
        ).reshape(2, *data_batch_shape, params.latent_dim)

        actual = conditional_mean(latent_variables, params)
        expected = torch.stack(
            tuple(
                latent_variables[index] @ params.loading[index].mT
                + params.offset[index]
                for index in range(2)
            )
        )

        assert actual.shape == (2, *data_batch_shape, params.observation_dim)
        torch.testing.assert_close(actual, expected)

    def test_rejects_invalid_params(self) -> None:
        """Parameters must use the Gaussian observation value object."""
        with pytest.raises(TypeError, match="GaussianObservationParams object"):
            conditional_mean(torch.ones(3), object())  # type: ignore[arg-type]

    def test_rejects_non_tensor_latent_variables(self) -> None:
        """Latent variables must be provided as a tensor."""
        with pytest.raises(
            TypeError,
            match=r"latent_variables must be a torch\.Tensor",
        ):
            conditional_mean([1.0, 2.0, 3.0], _make_params())  # type: ignore[arg-type]

    def test_rejects_nonfloating_latent_variables(self) -> None:
        """Latent variables must use a floating-point dtype."""
        with pytest.raises(TypeError, match="floating-point tensor"):
            conditional_mean(torch.ones(3, dtype=torch.int64), _make_params())

    @pytest.mark.parametrize("shape", [(), (2,), (4, 2)])
    def test_rejects_incompatible_latent_dimension(
        self, shape: tuple[int, ...]
    ) -> None:
        """The final dimension must match the loading matrix latent dimension."""
        with pytest.raises(ValueError, match="final dimension 3"):
            conditional_mean(torch.ones(shape), _make_params())

    def test_rejects_mismatched_dtype(self) -> None:
        """Latent variables and parameters must have the same dtype."""
        with pytest.raises(ValueError, match="identical dtypes"):
            conditional_mean(torch.ones(3, dtype=torch.float32), _make_params())

    def test_rejects_mismatched_parameter_batch_shape(self) -> None:
        """Latent variables must begin with the exact parameter batch shape."""
        params = _make_batched_params()
        latent_variables = torch.ones(3, 5, params.latent_dim, dtype=torch.float64)

        with pytest.raises(ValueError, match="must begin with the parameter batch"):
            conditional_mean(latent_variables, params)

    def test_rejects_missing_parameter_batch_dimensions(self) -> None:
        """A batched parameter object requires corresponding latent batches."""
        params = _make_batched_params()
        latent_variables = torch.ones(params.latent_dim, dtype=torch.float64)

        with pytest.raises(ValueError, match="must include the parameter batch"):
            conditional_mean(latent_variables, params)

    def test_rejects_mismatched_device(self) -> None:
        """Latent variables and parameters must reside on the same device."""
        with pytest.raises(ValueError, match="same device"):
            conditional_mean(
                torch.ones(3, dtype=torch.float64, device="meta"), _make_params()
            )


class TestConditionalDistribution:
    """Tests for the native PyTorch conditional distribution adapter."""

    def test_properties_match_model_parameters(self) -> None:
        """Distribution moments follow the linear mean and noise precision."""
        params = _make_params()
        latent_variables = torch.arange(12, dtype=torch.float64).reshape(4, 3)
        distribution = conditional_distribution(latent_variables, params)
        expected_mean = latent_variables @ params.loading.mT + params.offset
        expected_variance = params.noise_precision.reciprocal().expand_as(expected_mean)

        assert isinstance(distribution, torch.distributions.Independent)
        assert distribution.batch_shape == torch.Size((4,))
        assert distribution.event_shape == torch.Size((params.observation_dim,))
        torch.testing.assert_close(distribution.mean, expected_mean)
        torch.testing.assert_close(distribution.variance, expected_variance)

    def test_log_prob_matches_pytorch_reference(self) -> None:
        """Log probabilities agree with an independently constructed distribution."""
        params = _make_params()
        latent_variables = torch.arange(12, dtype=torch.float64).reshape(4, 3)
        observations = torch.arange(16, dtype=torch.float64).reshape(4, 4)
        distribution = conditional_distribution(latent_variables, params)
        expected_mean = latent_variables @ params.loading.mT + params.offset
        reference = torch.distributions.Independent(
            torch.distributions.Normal(
                expected_mean,
                params.noise_precision.rsqrt(),
                validate_args=False,
            ),
            1,
            validate_args=False,
        )

        actual = distribution.log_prob(observations)

        assert actual.shape == (4,)
        torch.testing.assert_close(actual, reference.log_prob(observations))

    def test_batched_parameters_define_distribution_batch_and_event_shapes(
        self,
    ) -> None:
        """Parameter and data batches remain separate from observed-vector events."""
        params = _make_batched_params()
        latent_variables = torch.arange(30, dtype=torch.float64).reshape(2, 5, 3)

        distribution = conditional_distribution(latent_variables, params)
        expected_mean = torch.stack(
            tuple(
                latent_variables[index] @ params.loading[index].mT
                + params.offset[index]
                for index in range(2)
            )
        )
        expected_variance = (
            params.noise_precision.reciprocal().unsqueeze(1).expand(2, 5, 4)
        )

        assert distribution.batch_shape == torch.Size((2, 5))
        # PyTorch treats each complete four-dimensional observed vector as one
        # event, while the two parameter draws and five data samples are batches.
        assert distribution.event_shape == torch.Size((params.observation_dim,))
        torch.testing.assert_close(distribution.mean, expected_mean)
        torch.testing.assert_close(distribution.variance, expected_variance)

    def test_log_prob_preserves_autograd(self) -> None:
        """Log probabilities remain connected to all differentiable inputs."""
        latent_variables = torch.randn(2, 5, 3, dtype=torch.float64, requires_grad=True)
        loading = torch.randn(2, 4, 3, dtype=torch.float64, requires_grad=True)
        offset = torch.randn(2, 4, dtype=torch.float64, requires_grad=True)
        raw_noise_precision = torch.randn(2, 4, dtype=torch.float64, requires_grad=True)
        noise_precision = F.softplus(raw_noise_precision) + 1e-6
        params = GaussianObservationParams(
            loading=loading,
            offset=offset,
            noise_precision=noise_precision,
        )
        observations = torch.randn(2, 5, 4, dtype=torch.float64)

        objective = (
            conditional_distribution(latent_variables, params)
            .log_prob(observations)
            .sum()
        )
        gradients = torch.autograd.grad(
            objective,
            (latent_variables, loading, offset, raw_noise_precision),
        )

        assert all(torch.isfinite(gradient).all() for gradient in gradients)

    @pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
    def test_preserves_dtype_and_device(self, dtype: torch.dtype) -> None:
        """Distribution statistics preserve input dtype and device."""
        params = _make_params(dtype=dtype)
        latent_variables = torch.ones(4, params.latent_dim, dtype=dtype)
        distribution = conditional_distribution(latent_variables, params)

        for statistic in (distribution.mean, distribution.variance):
            assert statistic.dtype == dtype
            assert statistic.device == latent_variables.device


class TestSampleObservations:
    """Tests for drawing from the conditional Gaussian observation model."""

    @pytest.mark.parametrize("data_batch_shape", [(), (5,), (3, 5)])
    def test_returns_expected_shape(self, data_batch_shape: tuple[int, ...]) -> None:
        """Observation draws preserve parameter and data batch dimensions."""
        params = _make_batched_params()
        latent_variables = torch.zeros(
            2,
            *data_batch_shape,
            params.latent_dim,
            dtype=torch.float64,
        )

        observations = sample_observations(
            latent_variables,
            params,
            generator=torch.Generator().manual_seed(0),
        )

        assert observations.shape == (
            2,
            *data_batch_shape,
            params.observation_dim,
        )

    def test_matches_mean_plus_scaled_noise(self) -> None:
        """A seeded draw agrees with the Gaussian reparameterization formula."""
        params = _make_batched_params()
        latent_variables = torch.arange(30, dtype=torch.float64).reshape(2, 5, 3)
        actual_generator = torch.Generator().manual_seed(7)
        reference_generator = torch.Generator().manual_seed(7)

        actual = sample_observations(
            latent_variables,
            params,
            generator=actual_generator,
        )
        # Evaluate each parameter realization separately so the reference does not
        # depend on the production implementation's broadcasting strategy.
        mean = torch.stack(
            tuple(
                latent_variables[index] @ params.loading[index].mT
                + params.offset[index]
                for index in range(2)
            )
        )
        noise = torch.randn(
            mean.shape,
            dtype=mean.dtype,
            device=mean.device,
            generator=reference_generator,
        )
        # Each parameter draw supplies one precision vector, shared by its five
        # associated data samples: (2, 4) -> (2, 1, 4).
        expected = mean + params.noise_precision.rsqrt().unsqueeze(1) * noise

        torch.testing.assert_close(actual, expected)

    def test_repeats_draws_from_identically_seeded_generators(self) -> None:
        """Equivalent local generator states produce equivalent observations."""
        params = _make_params()
        latent_variables = torch.ones(5, params.latent_dim, dtype=torch.float64)

        first = sample_observations(
            latent_variables,
            params,
            generator=torch.Generator().manual_seed(11),
        )
        second = sample_observations(
            latent_variables,
            params,
            generator=torch.Generator().manual_seed(11),
        )

        torch.testing.assert_close(first, second)

    @pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
    def test_preserves_dtype_and_device(self, dtype: torch.dtype) -> None:
        """Observation draws preserve the shared input dtype and device."""
        params = _make_params(dtype=dtype)
        latent_variables = torch.ones(5, params.latent_dim, dtype=dtype)

        observations = sample_observations(
            latent_variables,
            params,
            generator=torch.Generator().manual_seed(3),
        )

        assert observations.dtype == dtype
        assert observations.device == latent_variables.device

    def test_preserves_autograd(self) -> None:
        """Observation draws remain connected to all differentiable inputs."""
        latent_variables = torch.randn(2, 5, 3, dtype=torch.float64, requires_grad=True)
        loading = torch.randn(2, 4, 3, dtype=torch.float64, requires_grad=True)
        offset = torch.randn(2, 4, dtype=torch.float64, requires_grad=True)
        raw_noise_precision = torch.randn(2, 4, dtype=torch.float64, requires_grad=True)
        noise_precision = F.softplus(raw_noise_precision) + 1e-6
        params = GaussianObservationParams(
            loading=loading,
            offset=offset,
            noise_precision=noise_precision,
        )

        observations = sample_observations(
            latent_variables,
            params,
            generator=torch.Generator().manual_seed(13),
        )
        gradients = torch.autograd.grad(
            observations.square().sum(),
            (latent_variables, loading, offset, raw_noise_precision),
        )

        assert all(torch.isfinite(gradient).all() for gradient in gradients)
