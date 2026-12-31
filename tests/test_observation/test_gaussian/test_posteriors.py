"""Test posterior distributions for Gaussian observation models."""

from dataclasses import replace

import pytest
import torch

from latents.data import GroupLayout
from latents.distributions import DiagonalGaussianPosterior, GammaPosterior
from latents.observation.gaussian import (
    BayesianGaussianObservationPosterior,
    BayesianGaussianObservationSample,
    GaussianLoadingPosterior,
    GaussianObservationParams,
    conditional_distribution,
)


def _make_loading_posterior(
    *,
    dtype: torch.dtype = torch.float32,
) -> GaussianLoadingPosterior:
    """Construct a masked loading posterior for focused tests."""
    mean = torch.arange(1, 10, dtype=dtype).reshape(3, 3)

    # Each 3 x 3 lower-triangular matrix is a covariance factor for one loading
    # row. The first two rows belong to group 0; the third belongs to group 1.
    # covariance_factor: (observation_dim=3, latent_dim=3, latent_dim=3)
    covariance_factor = torch.tensor(
        [
            [[1.0, 0.0, 0.0], [0.5, 2.0, 0.0], [0.25, 0.75, 3.0]],
            [[1.5, 0.0, 0.0], [0.4, 2.5, 0.0], [0.2, 0.6, 3.5]],
            [[2.0, 0.0, 0.0], [0.3, 3.0, 0.0], [0.1, 0.5, 4.0]],
        ],
        dtype=dtype,
    )
    return GaussianLoadingPosterior(
        group_layout=GroupLayout((2, 1)),
        mean=mean,
        covariance_factor=covariance_factor,
        loading_mask=torch.tensor([[True, False, True], [False, True, True]]),
    )


def _make_observation_posterior(
    *,
    dtype: torch.dtype = torch.float32,
) -> BayesianGaussianObservationPosterior:
    """Construct a Bayesian observation posterior for focused tests."""
    return BayesianGaussianObservationPosterior(
        loading=_make_loading_posterior(dtype=dtype),
        ard=GammaPosterior(
            shape=torch.tensor([[2.0, 9.0, 3.0], [8.0, 4.0, 5.0]], dtype=dtype),
            rate=torch.tensor([[1.0, 3.0, 1.5], [4.0, 2.0, 2.5]], dtype=dtype),
        ),
        offset=DiagonalGaussianPosterior(
            mean=torch.tensor([0.5, -0.5, 1.0], dtype=dtype),
            std=torch.tensor([0.2, 0.3, 0.4], dtype=dtype),
        ),
        noise_precision=GammaPosterior(
            shape=torch.tensor([3.0, 4.0, 5.0], dtype=dtype),
            rate=torch.tensor([1.5, 2.0, 2.5], dtype=dtype),
        ),
    )


class TestGaussianLoadingPosterior:
    """Tests for masked Gaussian loading posteriors."""

    def test_derives_dimensions_and_expands_group_mask(self) -> None:
        """Dimensions and observation-level activity follow the group layout."""
        posterior = _make_loading_posterior()
        expected_mask = torch.tensor(
            [[True, False, True], [True, False, True], [False, True, True]]
        )

        assert posterior.observation_dim == 3
        assert posterior.latent_dim == 3
        assert torch.equal(posterior.observation_loading_mask, expected_mask)

    def test_zeros_inactive_means_and_factor_rows_and_columns(self) -> None:
        """Structural masks normalize inactive posterior entries to zero."""
        posterior = _make_loading_posterior()
        observation_mask = posterior.observation_loading_mask
        factor_mask = observation_mask.unsqueeze(-1) & observation_mask.unsqueeze(-2)

        # Masking inserts literal zeros, so these structural constraints are exact
        # rather than approximate floating-point comparisons.
        assert torch.count_nonzero(posterior.mean[~observation_mask]) == 0
        assert torch.count_nonzero(posterior.covariance_factor[~factor_mask]) == 0
        torch.testing.assert_close(
            posterior.mean[observation_mask],
            torch.arange(1, 10, dtype=torch.float32).reshape(3, 3)[observation_mask],
        )

    def test_preserves_active_mean_and_factor_entries(self) -> None:
        """Structural masking leaves active posterior parameters unchanged."""
        mean = torch.arange(1.0, 10.0).reshape(3, 3)
        covariance_factor = torch.tril(torch.arange(1.0, 28.0).reshape(3, 3, 3))
        posterior = GaussianLoadingPosterior(
            group_layout=GroupLayout((2, 1)),
            mean=mean,
            covariance_factor=covariance_factor,
            loading_mask=torch.tensor(
                [[True, False, True], [False, True, True]],
            ),
        )
        observation_mask = posterior.observation_loading_mask
        factor_mask = observation_mask.unsqueeze(-1) & observation_mask.unsqueeze(-2)

        torch.testing.assert_close(
            posterior.mean[observation_mask], mean[observation_mask]
        )
        torch.testing.assert_close(
            posterior.covariance_factor[factor_mask], covariance_factor[factor_mask]
        )

    def test_covariance_and_second_moment_follow_masked_factor(self) -> None:
        """Derived moments agree with independent tensor calculations."""
        posterior = _make_loading_posterior()
        expected_covariance = (
            posterior.covariance_factor @ posterior.covariance_factor.mT
        )
        expected_second_moment = expected_covariance + (
            posterior.mean.unsqueeze(-1) * posterior.mean.unsqueeze(-2)
        )

        torch.testing.assert_close(posterior.covariance, expected_covariance)
        torch.testing.assert_close(posterior.second_moment, expected_second_moment)

        # Any matrix entry involving an inactive latent variable must be exactly
        # zero. The outer mask makes both covariance axes explicit.
        observation_mask = posterior.observation_loading_mask
        matrix_mask = observation_mask.unsqueeze(-1) & observation_mask.unsqueeze(-2)
        assert torch.count_nonzero(posterior.covariance[~matrix_mask]) == 0
        assert torch.count_nonzero(posterior.second_moment[~matrix_mask]) == 0

    def test_default_sample_shape_matches_loading_matrix(self) -> None:
        """A single draw has the observation-by-latent matrix shape."""
        posterior = _make_loading_posterior()

        sample = posterior.sample(generator=torch.Generator().manual_seed(42))

        assert sample.shape == (posterior.observation_dim, posterior.latent_dim)

    def test_sample_prepends_sample_shape_and_detaches(self) -> None:
        """Ordinary draws add leading dimensions without tracking gradients."""
        mean = torch.ones(3, 3, dtype=torch.float64, requires_grad=True)
        covariance_factor = torch.eye(3, dtype=torch.float64).expand(3, 3, 3)
        posterior = GaussianLoadingPosterior(
            group_layout=GroupLayout((2, 1)),
            mean=mean,
            covariance_factor=covariance_factor,
            loading_mask=torch.ones(2, 3, dtype=torch.bool),
        )

        sample = posterior.sample(
            (2, 4),
            generator=torch.Generator().manual_seed(42),
        )

        assert sample.shape == (2, 4, 3, 3)
        assert sample.dtype == mean.dtype
        assert sample.device == mean.device
        assert not sample.requires_grad

    def test_sampling_with_seeded_generators_is_reproducible(self) -> None:
        """Equivalent local generator states produce equivalent loading draws."""
        posterior = _make_loading_posterior()
        generator_1 = torch.Generator().manual_seed(42)
        generator_2 = torch.Generator().manual_seed(42)

        sample_1 = posterior.sample((5,), generator=generator_1)
        sample_2 = posterior.sample((5,), generator=generator_2)

        torch.testing.assert_close(sample_1, sample_2, rtol=0, atol=0)

    def test_samples_are_zero_in_inactive_loading_blocks(self) -> None:
        """Structural loading constraints hold for every sampled matrix."""
        posterior = _make_loading_posterior()

        sample = posterior.rsample(
            (2, 4),
            generator=torch.Generator().manual_seed(42),
        )
        sample_mask = posterior.observation_loading_mask.expand(sample.shape)

        assert torch.count_nonzero(sample[~sample_mask]) == 0

    def test_rsample_preserves_only_active_parameter_gradients(self) -> None:
        """Reparameterized draws have no gradient paths through inactive blocks."""
        mean = torch.arange(1.0, 10.0, dtype=torch.float64).reshape(3, 3)
        mean.requires_grad_()
        covariance_factor = torch.tril(
            torch.arange(1.0, 28.0, dtype=torch.float64).reshape(3, 3, 3)
        )
        covariance_factor.requires_grad_()
        posterior = GaussianLoadingPosterior(
            group_layout=GroupLayout((2, 1)),
            mean=mean,
            covariance_factor=covariance_factor,
            loading_mask=torch.tensor(
                [[True, False, True], [False, True, True]],
            ),
        )

        sample = posterior.rsample(
            (5,),
            generator=torch.Generator().manual_seed(42),
        )
        mean_gradient, factor_gradient = torch.autograd.grad(
            sample.square().sum(), (mean, covariance_factor)
        )
        observation_mask = posterior.observation_loading_mask
        factor_mask = observation_mask.unsqueeze(-1) & observation_mask.unsqueeze(-2)

        assert torch.count_nonzero(mean_gradient[~observation_mask]) == 0
        assert torch.count_nonzero(factor_gradient[~factor_mask]) == 0
        assert torch.all(torch.isfinite(mean_gradient[observation_mask]))
        assert torch.all(torch.isfinite(factor_gradient[factor_mask]))
        assert torch.all(mean_gradient[observation_mask] != 0)
        assert torch.all(factor_gradient[factor_mask] != 0)

    def test_posterior_mean_column_squared_norm_groups_loading_rows(self) -> None:
        """Posterior-mean column norms sum loading rows within each group."""
        posterior = _make_loading_posterior()

        # Group 0 contains the first two loading rows; group 1 contains the last.
        expected = torch.tensor([[17.0, 0.0, 45.0], [0.0, 64.0, 81.0]])

        torch.testing.assert_close(
            posterior.posterior_mean_column_squared_norm,
            expected,
        )

    def test_expected_square_matches_second_moment_diagonal(self) -> None:
        """Expected squares equal the diagonal of each outer second moment."""
        posterior = _make_loading_posterior()

        expected = posterior.second_moment.diagonal(dim1=-2, dim2=-1)

        torch.testing.assert_close(posterior.expected_square, expected)

    def test_expected_column_squared_norm_includes_covariance(self) -> None:
        """Expected column norms include loading uncertainty within each group."""
        posterior = _make_loading_posterior()

        # The covariance contribution is the sum of each masked factor row squared.
        covariance_contribution = torch.tensor(
            [[3.25, 0.0, 21.3525], [0.0, 9.0, 16.25]]
        )
        expected = (
            posterior.posterior_mean_column_squared_norm + covariance_contribution
        )

        torch.testing.assert_close(posterior.expected_column_squared_norm, expected)

    def test_column_squared_norms_preserve_structural_mask_gradients(self) -> None:
        """Column norms have no value or gradient paths through inactive blocks."""
        mean = torch.arange(1.0, 10.0, dtype=torch.float64).reshape(3, 3)
        mean.requires_grad_()
        covariance_factor = torch.tril(
            torch.arange(1.0, 28.0, dtype=torch.float64).reshape(3, 3, 3)
        )
        covariance_factor.requires_grad_()
        posterior = GaussianLoadingPosterior(
            group_layout=GroupLayout((2, 1)),
            mean=mean,
            covariance_factor=covariance_factor,
            loading_mask=torch.tensor(
                [[True, False, True], [False, True, True]],
            ),
        )

        mean_gradient, factor_gradient = torch.autograd.grad(
            posterior.posterior_mean_column_squared_norm.sum()
            + posterior.expected_column_squared_norm.sum(),
            (mean, covariance_factor),
        )
        observation_mask = posterior.observation_loading_mask
        factor_mask = observation_mask.unsqueeze(-1) & observation_mask.unsqueeze(-2)
        active_lower_factor = factor_mask & torch.ones_like(factor_mask).tril()

        assert torch.count_nonzero(mean_gradient[~observation_mask]) == 0
        assert torch.count_nonzero(factor_gradient[~factor_mask]) == 0
        assert torch.all(mean_gradient[observation_mask] != 0)
        assert torch.all(factor_gradient[active_lower_factor] != 0)

    def test_masking_preserves_active_gradients_and_zeros_inactive_gradients(
        self,
    ) -> None:
        """Posterior moments depend only on active mean and factor entries."""
        mean = torch.arange(1.0, 10.0, dtype=torch.float64).reshape(3, 3)
        mean.requires_grad_()
        covariance_factor = torch.tril(
            torch.arange(1.0, 28.0, dtype=torch.float64).reshape(3, 3, 3)
        )
        covariance_factor.requires_grad_()
        posterior = GaussianLoadingPosterior(
            group_layout=GroupLayout((2, 1)),
            mean=mean,
            covariance_factor=covariance_factor,
            loading_mask=torch.tensor(
                [[True, False, True], [False, True, True]],
            ),
        )

        mean_gradient, factor_gradient = torch.autograd.grad(
            posterior.mean.sum()
            + posterior.covariance.sum()
            + posterior.second_moment.sum(),
            (mean, covariance_factor),
        )
        observation_mask = posterior.observation_loading_mask
        factor_mask = observation_mask.unsqueeze(-1) & observation_mask.unsqueeze(-2)

        # Boolean indexing isolates the inputs removed by torch.where. Exact zero
        # counts verify that no gradient path survives through those branches.
        assert torch.count_nonzero(mean_gradient[~observation_mask]) == 0
        assert torch.count_nonzero(factor_gradient[~factor_mask]) == 0
        assert torch.all(mean_gradient[observation_mask] != 0)
        assert torch.all(factor_gradient[factor_mask] != 0)

    @pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
    def test_preserves_dtype_and_device(self, dtype: torch.dtype) -> None:
        """Posterior tensors and moments preserve input dtype and device."""
        posterior = _make_loading_posterior(dtype=dtype)

        for tensor in (
            posterior.mean,
            posterior.covariance_factor,
            posterior.covariance,
            posterior.second_moment,
            posterior.expected_square,
            posterior.posterior_mean_column_squared_norm,
            posterior.expected_column_squared_norm,
        ):
            assert tensor.dtype == dtype
            assert tensor.device.type == "cpu"
        assert posterior.loading_mask.dtype == torch.bool
        assert posterior.observation_loading_mask.device.type == "cpu"

    def test_uses_identity_equality(self) -> None:
        """Equivalent loading posteriors compare by identity."""
        posterior = _make_loading_posterior()

        assert posterior == posterior
        assert posterior != replace(posterior)


class TestGaussianLoadingPosteriorValidation:
    """Tests for loading posterior structural invariants."""

    @pytest.mark.parametrize(
        ("field", "value"),
        [
            ("mean", 1.0),
            ("covariance_factor", 1.0),
            ("loading_mask", 1.0),
        ],
    )
    def test_rejects_non_tensor_parameters(self, field: str, value: object) -> None:
        """Every posterior parameter must be a tensor."""
        posterior = _make_loading_posterior()
        parameters = {
            "group_layout": posterior.group_layout,
            "mean": posterior.mean,
            "covariance_factor": posterior.covariance_factor,
            "loading_mask": posterior.loading_mask,
        }
        parameters[field] = value

        with pytest.raises(TypeError, match=f"{field} must be a torch.Tensor"):
            GaussianLoadingPosterior(**parameters)  # type: ignore[arg-type]

    @pytest.mark.parametrize("field", ["mean", "covariance_factor"])
    def test_rejects_nonfloating_parameters(self, field: str) -> None:
        """Numerical posterior parameters must use floating-point dtypes."""
        posterior = _make_loading_posterior()
        parameters = {
            "group_layout": posterior.group_layout,
            "mean": posterior.mean,
            "covariance_factor": posterior.covariance_factor,
            "loading_mask": posterior.loading_mask,
        }
        parameters[field] = parameters[field].to(torch.int64)

        with pytest.raises(TypeError, match=f"{field} must be a floating-point tensor"):
            GaussianLoadingPosterior(**parameters)

    @pytest.mark.parametrize(
        ("field", "value", "match"),
        [
            ("mean", torch.ones(3), "mean must have shape"),
            ("mean", torch.ones(2, 3), "mean must have shape"),
            ("mean", torch.ones(3, 0), "at least one latent dimension"),
            (
                "covariance_factor",
                torch.ones(3, 3),
                "covariance_factor must have shape",
            ),
            (
                "covariance_factor",
                torch.ones(3, 2, 2),
                "covariance_factor must have shape",
            ),
            (
                "loading_mask",
                torch.ones(3, 3, dtype=torch.bool),
                "loading_mask must have shape",
            ),
            (
                "loading_mask",
                torch.ones(2, 2, dtype=torch.bool),
                "loading_mask must have shape",
            ),
        ],
    )
    def test_rejects_incompatible_shapes(
        self,
        field: str,
        value: torch.Tensor,
        match: str,
    ) -> None:
        """Posterior tensors must match the group layout and latent dimensionality."""
        posterior = _make_loading_posterior()
        parameters = {
            "group_layout": posterior.group_layout,
            "mean": posterior.mean,
            "covariance_factor": posterior.covariance_factor,
            "loading_mask": posterior.loading_mask,
        }
        parameters[field] = value

        with pytest.raises(ValueError, match=match):
            GaussianLoadingPosterior(**parameters)

    def test_rejects_non_boolean_mask(self) -> None:
        """The loading mask must have Boolean dtype."""
        posterior = _make_loading_posterior()

        with pytest.raises(TypeError, match="Boolean dtype"):
            GaussianLoadingPosterior(
                group_layout=posterior.group_layout,
                mean=posterior.mean,
                covariance_factor=posterior.covariance_factor,
                loading_mask=posterior.loading_mask.to(torch.float32),
            )

    def test_rejects_mismatched_dtype(self) -> None:
        """The loading mean and covariance factor must have one dtype."""
        posterior = _make_loading_posterior()

        with pytest.raises(ValueError, match="identical dtypes"):
            GaussianLoadingPosterior(
                group_layout=posterior.group_layout,
                mean=posterior.mean,
                covariance_factor=posterior.covariance_factor.to(torch.float64),
                loading_mask=posterior.loading_mask,
            )

    @pytest.mark.parametrize("field", ["covariance_factor", "loading_mask"])
    def test_rejects_mismatched_device(self, field: str) -> None:
        """All posterior tensors must reside on the same device."""
        posterior = _make_loading_posterior()
        parameters = {
            "group_layout": posterior.group_layout,
            "mean": posterior.mean,
            "covariance_factor": posterior.covariance_factor,
            "loading_mask": posterior.loading_mask,
        }
        parameters[field] = parameters[field].to("meta")

        with pytest.raises(ValueError, match="same device"):
            GaussianLoadingPosterior(**parameters)

    def test_rejects_invalid_layout(self) -> None:
        """The posterior must carry validated group metadata."""
        posterior = _make_loading_posterior()

        with pytest.raises(TypeError, match="group_layout must be a GroupLayout"):
            GaussianLoadingPosterior(
                group_layout=(2, 1),  # type: ignore[arg-type]
                mean=posterior.mean,
                covariance_factor=posterior.covariance_factor,
                loading_mask=posterior.loading_mask,
            )


class TestBayesianGaussianObservationPosterior:
    """Tests for composed Bayesian Gaussian observation posteriors."""

    def test_derives_layout_and_dimensions_from_loading(self) -> None:
        """Structural metadata follows the loading posterior."""
        posterior = _make_observation_posterior()

        assert posterior.group_layout is posterior.loading.group_layout
        assert posterior.observation_dim == 3
        assert posterior.latent_dim == 3

    def test_normalizes_inactive_ard_entries(self) -> None:
        """Inactive ARD parameters become finite unit placeholders."""
        posterior = _make_observation_posterior()
        active_mask = posterior.loading.loading_mask

        torch.testing.assert_close(
            posterior.ard.shape,
            torch.tensor([[2.0, 1.0, 3.0], [1.0, 4.0, 5.0]]),
        )
        torch.testing.assert_close(
            posterior.ard.rate,
            torch.tensor([[1.0, 1.0, 1.5], [1.0, 2.0, 2.5]]),
        )
        assert torch.all(posterior.ard.shape[~active_mask] == 1)
        assert torch.all(posterior.ard.rate[~active_mask] == 1)

    def test_inactive_ard_entries_have_zero_gradients(self) -> None:
        """ARD statistics depend only on structurally active inputs."""
        shape = torch.tensor(
            [[2.0, 9.0, 3.0], [8.0, 4.0, 5.0]],
            dtype=torch.float64,
            requires_grad=True,
        )
        rate = torch.tensor(
            [[1.0, 3.0, 1.5], [4.0, 2.0, 2.5]],
            dtype=torch.float64,
            requires_grad=True,
        )
        reference = _make_observation_posterior(dtype=torch.float64)
        posterior = BayesianGaussianObservationPosterior(
            loading=reference.loading,
            ard=GammaPosterior(shape=shape, rate=rate),
            offset=reference.offset,
            noise_precision=reference.noise_precision,
        )

        shape_gradient, rate_gradient = torch.autograd.grad(
            posterior.ard.mean.sum()
            + posterior.ard.variance.sum()
            + posterior.ard.expected_log.sum(),
            (shape, rate),
        )
        active_mask = posterior.loading.loading_mask

        # The inactive source entries feed constant torch.where branches, so no
        # gradient path should remain through those positions.
        assert torch.count_nonzero(shape_gradient[~active_mask]) == 0
        assert torch.count_nonzero(rate_gradient[~active_mask]) == 0
        assert torch.all(torch.isfinite(shape_gradient[active_mask]))
        assert torch.all(torch.isfinite(rate_gradient[active_mask]))
        assert torch.all(shape_gradient[active_mask] != 0)
        assert torch.all(rate_gradient[active_mask] != 0)

    def test_mean_parameters_uses_component_means(self) -> None:
        """Posterior means form concrete Gaussian observation parameters."""
        posterior = _make_observation_posterior()

        params = posterior.mean_parameters

        assert isinstance(params, GaussianObservationParams)
        assert params.loading is posterior.loading.mean
        assert params.offset is posterior.offset.mean
        torch.testing.assert_close(
            params.noise_precision,
            posterior.noise_precision.mean,
        )

    def test_mean_parameters_preserves_autograd(self) -> None:
        """Concrete posterior means remain connected to differentiable inputs."""
        loading_mean = torch.arange(
            1.0, 10.0, dtype=torch.float64, requires_grad=True
        ).reshape(3, 3)
        offset_mean = torch.tensor(
            [0.5, -0.5, 1.0], dtype=torch.float64, requires_grad=True
        )
        noise_shape = torch.tensor(
            [3.0, 4.0, 5.0], dtype=torch.float64, requires_grad=True
        )
        noise_rate = torch.tensor(
            [1.5, 2.0, 2.5], dtype=torch.float64, requires_grad=True
        )
        posterior = BayesianGaussianObservationPosterior(
            loading=GaussianLoadingPosterior(
                group_layout=GroupLayout((2, 1)),
                mean=loading_mean,
                covariance_factor=torch.eye(3, dtype=torch.float64).expand(3, 3, 3),
                loading_mask=torch.tensor(
                    [[True, False, True], [False, True, True]],
                ),
            ),
            ard=GammaPosterior(
                shape=torch.ones(2, 3, dtype=torch.float64),
                rate=torch.ones(2, 3, dtype=torch.float64),
            ),
            offset=DiagonalGaussianPosterior(
                mean=offset_mean,
                std=torch.ones(3, dtype=torch.float64),
            ),
            noise_precision=GammaPosterior(shape=noise_shape, rate=noise_rate),
        )

        params = posterior.mean_parameters
        gradients = torch.autograd.grad(
            params.loading.sum() + params.offset.sum() + params.noise_precision.sum(),
            (loading_mean, offset_mean, noise_shape, noise_rate),
        )
        active_mask = posterior.loading.observation_loading_mask

        # Loading normalization removes inactive entries before they reach the
        # concrete mean parameters.
        assert torch.count_nonzero(gradients[0][~active_mask]) == 0
        assert torch.all(gradients[0][active_mask] != 0)
        assert all(torch.isfinite(gradient).all() for gradient in gradients)

    def test_rsample_draws_complete_batched_parameters(self) -> None:
        """Independent draws become the parameter batch dimensions."""
        posterior = _make_observation_posterior(dtype=torch.float64)

        sample = posterior.rsample(
            (2, 4),
            generator=torch.Generator().manual_seed(42),
        )

        assert isinstance(sample, BayesianGaussianObservationSample)
        assert sample.group_layout is posterior.group_layout
        assert sample.loading_mask is posterior.loading.loading_mask
        assert sample.batch_shape == torch.Size((2, 4))
        assert sample.params.loading.shape == (2, 4, 3, 3)
        assert sample.params.offset.shape == (2, 4, 3)
        assert sample.params.noise_precision.shape == (2, 4, 3)
        assert sample.ard.shape == (2, 4, 2, 3)
        assert sample.params.loading.dtype == torch.float64
        assert sample.params.loading.device.type == "cpu"

    def test_sampling_with_seeded_generators_is_reproducible(self) -> None:
        """Equivalent local generator states reproduce every component draw."""
        posterior = _make_observation_posterior()

        sample_1 = posterior.sample(
            (5,),
            generator=torch.Generator().manual_seed(42),
        )
        sample_2 = posterior.sample(
            (5,),
            generator=torch.Generator().manual_seed(42),
        )

        for value_1, value_2 in (
            (sample_1.params.loading, sample_2.params.loading),
            (sample_1.params.offset, sample_2.params.offset),
            (sample_1.params.noise_precision, sample_2.params.noise_precision),
            (sample_1.ard, sample_2.ard),
        ):
            torch.testing.assert_close(value_1, value_2, rtol=0, atol=0)

    def test_sample_detaches_every_component(self) -> None:
        """Ordinary sampling does not retain posterior gradient paths."""
        posterior = _make_observation_posterior(dtype=torch.float64)
        for parameter in (
            posterior.loading.mean,
            posterior.loading.covariance_factor,
            posterior.ard.shape,
            posterior.ard.rate,
            posterior.offset.mean,
            posterior.offset.std,
            posterior.noise_precision.shape,
            posterior.noise_precision.rate,
        ):
            parameter.requires_grad_()

        sample = posterior.sample(
            (2,),
            generator=torch.Generator().manual_seed(42),
        )

        assert not sample.params.loading.requires_grad
        assert not sample.params.offset.requires_grad
        assert not sample.params.noise_precision.requires_grad
        assert not sample.ard.requires_grad

    def test_rsample_preserves_only_active_parameter_gradients(self) -> None:
        """Reparameterized draws exclude structurally inactive source entries."""
        loading_mean = torch.arange(
            1.0, 10.0, dtype=torch.float64, requires_grad=True
        ).reshape(3, 3)
        loading_factor = torch.eye(3, dtype=torch.float64).expand(3, 3, 3).clone()
        loading_factor.requires_grad_()
        ard_shape = torch.full((2, 3), 3.0, dtype=torch.float64, requires_grad=True)
        ard_rate = torch.full((2, 3), 2.0, dtype=torch.float64, requires_grad=True)
        offset_mean = torch.zeros(3, dtype=torch.float64, requires_grad=True)
        offset_std = torch.ones(3, dtype=torch.float64, requires_grad=True)
        noise_shape = torch.full((3,), 3.0, dtype=torch.float64, requires_grad=True)
        noise_rate = torch.full((3,), 2.0, dtype=torch.float64, requires_grad=True)
        posterior = BayesianGaussianObservationPosterior(
            loading=GaussianLoadingPosterior(
                group_layout=GroupLayout((2, 1)),
                mean=loading_mean,
                covariance_factor=loading_factor,
                loading_mask=torch.tensor(
                    [[True, False, True], [False, True, True]],
                ),
            ),
            ard=GammaPosterior(shape=ard_shape, rate=ard_rate),
            offset=DiagonalGaussianPosterior(mean=offset_mean, std=offset_std),
            noise_precision=GammaPosterior(shape=noise_shape, rate=noise_rate),
        )

        sample = posterior.rsample(
            (4,),
            generator=torch.Generator().manual_seed(42),
        )
        source_parameters = (
            loading_mean,
            loading_factor,
            ard_shape,
            ard_rate,
            offset_mean,
            offset_std,
            noise_shape,
            noise_rate,
        )
        gradients = torch.autograd.grad(
            sample.params.loading.square().sum()
            + sample.params.offset.square().sum()
            + sample.params.noise_precision.sum()
            + sample.ard.sum(),
            source_parameters,
        )
        observation_mask = posterior.loading.observation_loading_mask
        factor_mask = observation_mask.unsqueeze(-1) & observation_mask.unsqueeze(-2)
        ard_mask = posterior.loading.loading_mask

        assert all(torch.isfinite(gradient).all() for gradient in gradients)
        assert torch.count_nonzero(gradients[0][~observation_mask]) == 0
        assert torch.count_nonzero(gradients[1][~factor_mask]) == 0
        assert torch.count_nonzero(gradients[2][~ard_mask]) == 0
        assert torch.count_nonzero(gradients[3][~ard_mask]) == 0
        assert torch.count_nonzero(gradients[0][observation_mask]) > 0
        assert torch.count_nonzero(gradients[1][factor_mask]) > 0
        assert torch.count_nonzero(gradients[2][ard_mask]) > 0
        assert torch.count_nonzero(gradients[3][ard_mask]) > 0

    def test_sampled_parameters_support_batched_likelihoods(self) -> None:
        """Posterior draws can evaluate matching batches of latent variables."""
        posterior = _make_observation_posterior()
        sample = posterior.rsample(
            (2,),
            generator=torch.Generator().manual_seed(42),
        )
        latent_variables = torch.zeros(2, 5, posterior.latent_dim)

        distribution = conditional_distribution(latent_variables, sample.params)

        assert distribution.batch_shape == torch.Size((2, 5))
        assert distribution.event_shape == torch.Size((posterior.observation_dim,))

    @pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
    def test_preserves_dtype_and_device(self, dtype: torch.dtype) -> None:
        """All components and mean parameters preserve dtype and device."""
        posterior = _make_observation_posterior(dtype=dtype)

        for tensor in (
            posterior.loading.mean,
            posterior.ard.shape,
            posterior.offset.mean,
            posterior.noise_precision.shape,
            posterior.mean_parameters.noise_precision,
        ):
            assert tensor.dtype == dtype
            assert tensor.device.type == "cpu"

    def test_uses_identity_equality(self) -> None:
        """Equivalent observation posteriors compare by identity."""
        posterior = _make_observation_posterior()

        assert posterior == posterior
        assert posterior != replace(posterior)


class TestBayesianGaussianObservationPosteriorValidation:
    """Tests for aggregate posterior compatibility."""

    @pytest.mark.parametrize(
        "field",
        ["loading", "ard", "offset", "noise_precision"],
    )
    def test_rejects_invalid_component_types(self, field: str) -> None:
        """Every field must contain its prescribed posterior type."""
        posterior = _make_observation_posterior()
        components = {
            "loading": posterior.loading,
            "ard": posterior.ard,
            "offset": posterior.offset,
            "noise_precision": posterior.noise_precision,
        }
        components[field] = object()

        with pytest.raises(TypeError, match=f"{field} must be a"):
            BayesianGaussianObservationPosterior(**components)  # type: ignore[arg-type]

    @pytest.mark.parametrize(
        ("field", "value", "match"),
        [
            (
                "ard",
                GammaPosterior(shape=torch.ones(1, 3), rate=torch.ones(1, 3)),
                "ard must have shape",
            ),
            (
                "ard",
                GammaPosterior(shape=torch.ones(2, 2), rate=torch.ones(2, 2)),
                "ard must have shape",
            ),
            (
                "offset",
                DiagonalGaussianPosterior(mean=torch.ones(2), std=torch.ones(2)),
                "offset must have shape",
            ),
            (
                "noise_precision",
                GammaPosterior(shape=torch.ones(2), rate=torch.ones(2)),
                "noise_precision must have shape",
            ),
        ],
    )
    def test_rejects_incompatible_shapes(
        self,
        field: str,
        value: object,
        match: str,
    ) -> None:
        """Component shapes must match the loading posterior structure."""
        posterior = _make_observation_posterior()
        components = {
            "loading": posterior.loading,
            "ard": posterior.ard,
            "offset": posterior.offset,
            "noise_precision": posterior.noise_precision,
        }
        components[field] = value

        with pytest.raises(ValueError, match=match):
            BayesianGaussianObservationPosterior(**components)  # type: ignore[arg-type]

    @pytest.mark.parametrize("field", ["ard", "offset", "noise_precision"])
    def test_rejects_mismatched_dtype(self, field: str) -> None:
        """All aggregate components must have the loading dtype."""
        posterior = _make_observation_posterior()
        components = {
            "loading": posterior.loading,
            "ard": posterior.ard,
            "offset": posterior.offset,
            "noise_precision": posterior.noise_precision,
        }
        if field == "offset":
            value = posterior.offset
            components[field] = DiagonalGaussianPosterior(
                mean=value.mean.to(torch.float64),
                std=value.std.to(torch.float64),
            )
        else:
            value = posterior.ard if field == "ard" else posterior.noise_precision
            components[field] = GammaPosterior(
                shape=value.shape.to(torch.float64),
                rate=value.rate.to(torch.float64),
            )

        with pytest.raises(ValueError, match="identical dtypes"):
            BayesianGaussianObservationPosterior(**components)

    @pytest.mark.parametrize("field", ["ard", "offset", "noise_precision"])
    def test_rejects_mismatched_device(self, field: str) -> None:
        """All aggregate components must reside on the loading device."""
        posterior = _make_observation_posterior()
        components = {
            "loading": posterior.loading,
            "ard": posterior.ard,
            "offset": posterior.offset,
            "noise_precision": posterior.noise_precision,
        }
        if field == "offset":
            value = posterior.offset
            components[field] = DiagonalGaussianPosterior(
                mean=value.mean.to("meta"),
                std=value.std.to("meta"),
            )
        else:
            value = posterior.ard if field == "ard" else posterior.noise_precision
            components[field] = GammaPosterior(
                shape=value.shape.to("meta"),
                rate=value.rate.to("meta"),
            )

        with pytest.raises(ValueError, match="same device"):
            BayesianGaussianObservationPosterior(**components)
