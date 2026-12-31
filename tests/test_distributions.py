"""Test reusable posterior distribution value objects."""

from dataclasses import replace

import pytest
import torch

from latents.distributions import (
    DiagonalGaussianPosterior,
    FullCovarianceGaussianPosterior,
    GammaPosterior,
)

PosteriorValue = (
    DiagonalGaussianPosterior | FullCovarianceGaussianPosterior | GammaPosterior
)


@pytest.mark.parametrize(
    "posterior",
    [
        DiagonalGaussianPosterior(mean=torch.zeros(2), std=torch.ones(2)),
        FullCovarianceGaussianPosterior(
            mean=torch.zeros(2), covariance_cholesky=torch.eye(2)
        ),
        GammaPosterior(shape=torch.ones(2), rate=torch.ones(2)),
    ],
)
def test_posterior_value_objects_use_identity_equality(
    posterior: PosteriorValue,
) -> None:
    """Equivalent posterior instances compare by identity rather than tensor values."""
    assert posterior == posterior
    assert posterior != replace(posterior)


@pytest.mark.parametrize(
    "posterior",
    [
        DiagonalGaussianPosterior(mean=torch.zeros(2), std=torch.ones(2)),
        FullCovarianceGaussianPosterior(
            mean=torch.zeros(2), covariance_cholesky=torch.eye(2)
        ),
        GammaPosterior(shape=torch.full((2,), 2.0), rate=torch.ones(2)),
    ],
    ids=["diagonal_gaussian", "full_covariance_gaussian", "gamma"],
)
def test_sampling_with_seeded_generators_is_reproducible(
    posterior: PosteriorValue,
) -> None:
    """Equivalent local generator states produce equivalent draws."""
    generator_1 = torch.Generator().manual_seed(42)
    generator_2 = torch.Generator().manual_seed(42)

    sample_1 = posterior.sample((4,), generator=generator_1)
    sample_2 = posterior.sample((4,), generator=generator_2)

    torch.testing.assert_close(sample_1, sample_2, rtol=0, atol=0)


@pytest.mark.parametrize(
    ("posterior", "expected_shape"),
    [
        (
            DiagonalGaussianPosterior(mean=torch.zeros(2, 3), std=torch.ones(2, 3)),
            (2, 3),
        ),
        (
            FullCovarianceGaussianPosterior(
                mean=torch.zeros(5, 3), covariance_cholesky=torch.eye(3)
            ),
            (5, 3),
        ),
        (
            GammaPosterior(shape=torch.full((2, 3), 2.0), rate=torch.ones(2, 3)),
            (2, 3),
        ),
    ],
    ids=["diagonal_gaussian", "full_covariance_gaussian", "gamma"],
)
def test_default_sample_shape_adds_no_leading_dimensions(
    posterior: PosteriorValue,
    expected_shape: tuple[int, ...],
) -> None:
    """The default sampling calls preserve the parameter-defined dimensions."""
    sample = posterior.sample(generator=torch.Generator().manual_seed(42))
    reparameterized_sample = posterior.rsample(
        generator=torch.Generator().manual_seed(42)
    )

    assert sample.shape == expected_shape
    assert reparameterized_sample.shape == expected_shape


class TestDiagonalGaussianPosterior:
    """Tests for diagonal Gaussian parameters and derived statistics."""

    @pytest.mark.parametrize("parameter_shape", [(), (2, 3)])
    def test_construction_preserves_parameters(
        self, parameter_shape: tuple[int, ...]
    ) -> None:
        """Construction retains scalar and batched parameter tensors."""
        mean = torch.full(parameter_shape, 2.0)
        std = torch.full(parameter_shape, 3.0)

        posterior = DiagonalGaussianPosterior(mean=mean, std=std)

        assert posterior.mean is mean
        assert posterior.std is std

    def test_properties_match_pytorch_distribution(self) -> None:
        """Derived moments agree with PyTorch's Normal distribution."""
        mean = torch.tensor([[1.5, 2.0], [3.0, 4.5]], dtype=torch.float64)
        std = torch.tensor([[0.5, 1.0], [2.0, 3.0]], dtype=torch.float64)
        posterior = DiagonalGaussianPosterior(mean=mean, std=std)
        reference = torch.distributions.Normal(loc=mean, scale=std)

        torch.testing.assert_close(posterior.mean, reference.mean)
        torch.testing.assert_close(posterior.variance, reference.variance)
        torch.testing.assert_close(
            posterior.second_moment,
            reference.variance + reference.mean.square(),
        )

    def test_properties_preserve_autograd(self) -> None:
        """Derived statistics remain differentiable with finite gradients."""
        mean = torch.tensor([1.5, 2.5], dtype=torch.float64, requires_grad=True)
        std = torch.tensor([0.75, 1.25], dtype=torch.float64, requires_grad=True)
        posterior = DiagonalGaussianPosterior(mean=mean, std=std)

        objective = posterior.variance.sum() + posterior.second_moment.sum()
        mean_grad, std_grad = torch.autograd.grad(objective, (mean, std))

        assert torch.isfinite(mean_grad).all()
        assert torch.isfinite(std_grad).all()

    def test_sample_prepends_sample_shape_and_detaches(self) -> None:
        """Ordinary draws add leading dimensions without tracking gradients."""
        mean = torch.zeros(2, 3, dtype=torch.float64, requires_grad=True)
        std = torch.ones(2, 3, dtype=torch.float64, requires_grad=True)
        posterior = DiagonalGaussianPosterior(mean=mean, std=std)

        sample = posterior.sample(
            (4, 5),
            generator=torch.Generator().manual_seed(42),
        )

        assert sample.shape == (4, 5, 2, 3)
        assert sample.dtype == mean.dtype
        assert sample.device == mean.device
        assert not sample.requires_grad

    def test_rsample_preserves_autograd(self) -> None:
        """Reparameterized draws remain connected to both parameters."""
        mean = torch.zeros(2, dtype=torch.float64, requires_grad=True)
        std = torch.ones(2, dtype=torch.float64, requires_grad=True)
        posterior = DiagonalGaussianPosterior(mean=mean, std=std)

        sample = posterior.rsample(
            (4,),
            generator=torch.Generator().manual_seed(42),
        )
        mean_gradient, std_gradient = torch.autograd.grad(sample.sum(), (mean, std))

        assert torch.isfinite(mean_gradient).all()
        assert torch.isfinite(std_gradient).all()

    @pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
    def test_properties_preserve_dtype_and_device(self, dtype: torch.dtype) -> None:
        """Derived statistics retain parameter dtype and device."""
        mean = torch.tensor([2.0, 3.0], dtype=dtype)
        std = torch.tensor([1.0, 4.0], dtype=dtype)
        posterior = DiagonalGaussianPosterior(mean=mean, std=std)

        for statistic in (posterior.variance, posterior.second_moment):
            assert statistic.dtype == dtype
            assert statistic.device == mean.device

    @pytest.mark.parametrize("field", ["mean", "std"])
    def test_rejects_non_tensor_parameters(self, field: str) -> None:
        """Both parameters must be tensors."""
        parameters = {
            "mean": torch.tensor([2.0]),
            "std": torch.tensor([3.0]),
        }
        parameters[field] = 1.0  # type: ignore[assignment]

        with pytest.raises(TypeError, match=f"{field} must be a torch.Tensor"):
            DiagonalGaussianPosterior(**parameters)  # type: ignore[arg-type]

    def test_rejects_nonfloating_parameters(self) -> None:
        """Gaussian parameters must use a floating-point dtype."""
        with pytest.raises(TypeError, match="mean must be a floating-point tensor"):
            DiagonalGaussianPosterior(
                mean=torch.tensor([2]),
                std=torch.tensor([3]),
            )

    def test_rejects_mismatched_shapes(self) -> None:
        """Mean and standard deviation tensors must have identical shapes."""
        with pytest.raises(ValueError, match="identical shapes"):
            DiagonalGaussianPosterior(
                mean=torch.ones(2),
                std=torch.ones(2, 1),
            )

    def test_rejects_mismatched_dtypes(self) -> None:
        """Mean and standard deviation tensors must have identical dtypes."""
        with pytest.raises(ValueError, match="identical dtypes"):
            DiagonalGaussianPosterior(
                mean=torch.ones(2, dtype=torch.float32),
                std=torch.ones(2, dtype=torch.float64),
            )

    def test_rejects_mismatched_devices(self) -> None:
        """Mean and standard deviation tensors must reside on the same device."""
        with pytest.raises(ValueError, match="same device"):
            DiagonalGaussianPosterior(
                mean=torch.ones(2),
                std=torch.ones(2, device="meta"),
            )


class TestFullCovarianceGaussianPosterior:
    """Tests for full-covariance Gaussian parameters and statistics."""

    @pytest.mark.parametrize(
        ("mean_shape", "factor_shape"),
        [((3,), (3, 3)), ((5, 3), (3, 3)), ((5, 3), (5, 3, 3))],
    )
    def test_construction_preserves_parameters(
        self,
        mean_shape: tuple[int, ...],
        factor_shape: tuple[int, ...],
    ) -> None:
        """Construction retains unbatched, shared, and batched parameters."""
        mean = torch.zeros(mean_shape)
        covariance_cholesky = torch.eye(3).expand(factor_shape).clone()

        posterior = FullCovarianceGaussianPosterior(
            mean=mean,
            covariance_cholesky=covariance_cholesky,
        )

        assert posterior.mean is mean
        assert posterior.covariance_cholesky is covariance_cholesky

    @pytest.mark.parametrize("shared_factor", [True, False])
    def test_properties_match_pytorch_distribution(self, shared_factor: bool) -> None:
        """Derived moments agree with PyTorch's multivariate Normal distribution."""
        mean = torch.tensor([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]], dtype=torch.float64)
        factor = torch.tensor([[1.0, 0.0], [0.25, 0.75]], dtype=torch.float64)
        covariance_cholesky = (
            factor if shared_factor else factor.expand(3, 2, 2).clone()
        )
        posterior = FullCovarianceGaussianPosterior(
            mean=mean,
            covariance_cholesky=covariance_cholesky,
        )
        reference = torch.distributions.MultivariateNormal(
            loc=mean,
            scale_tril=covariance_cholesky,
        )

        torch.testing.assert_close(posterior.mean, reference.mean)
        torch.testing.assert_close(posterior.covariance, reference.covariance_matrix)
        torch.testing.assert_close(
            posterior.second_moment,
            reference.covariance_matrix
            + reference.mean.unsqueeze(-1) * reference.mean.unsqueeze(-2),
        )

    def test_shared_factor_broadcasts_without_changing_storage(self) -> None:
        """A shared factor produces one covariance matrix per mean vector."""
        mean = torch.zeros(5, 3)
        covariance_cholesky = torch.eye(3)
        posterior = FullCovarianceGaussianPosterior(
            mean=mean,
            covariance_cholesky=covariance_cholesky,
        )

        assert posterior.covariance_cholesky.shape == (3, 3)
        assert posterior.covariance.shape == (5, 3, 3)
        assert posterior.second_moment.shape == (5, 3, 3)

    def test_properties_preserve_autograd(self) -> None:
        """Derived statistics remain differentiable with finite gradients."""
        mean = torch.tensor(
            [[1.5, 2.5], [3.5, 4.5]], dtype=torch.float64, requires_grad=True
        )
        covariance_cholesky = torch.tensor(
            [[1.0, 0.0], [0.25, 0.75]],
            dtype=torch.float64,
            requires_grad=True,
        )
        posterior = FullCovarianceGaussianPosterior(
            mean=mean,
            covariance_cholesky=covariance_cholesky,
        )

        objective = posterior.covariance.sum() + posterior.second_moment.sum()
        mean_grad, factor_grad = torch.autograd.grad(
            objective, (mean, covariance_cholesky)
        )

        assert torch.isfinite(mean_grad).all()
        assert torch.isfinite(factor_grad).all()

    @pytest.mark.parametrize("batched_factor", [False, True])
    def test_sample_prepends_sample_shape_and_detaches(
        self, batched_factor: bool
    ) -> None:
        """Ordinary draws support shared and batched covariance factors."""
        mean = torch.zeros(5, 3, dtype=torch.float64, requires_grad=True)
        factor = torch.eye(3, dtype=torch.float64)
        covariance_cholesky = (
            factor.expand(5, 3, 3).clone() if batched_factor else factor
        ).requires_grad_()
        posterior = FullCovarianceGaussianPosterior(
            mean=mean,
            covariance_cholesky=covariance_cholesky,
        )

        sample = posterior.sample(
            (2, 4),
            generator=torch.Generator().manual_seed(42),
        )

        assert sample.shape == (2, 4, 5, 3)
        assert sample.dtype == mean.dtype
        assert sample.device == mean.device
        assert not sample.requires_grad

    def test_rsample_preserves_autograd(self) -> None:
        """Reparameterized draws remain connected to means and covariance factors."""
        mean = torch.zeros(5, 3, dtype=torch.float64, requires_grad=True)
        covariance_cholesky = torch.eye(3, dtype=torch.float64, requires_grad=True)
        posterior = FullCovarianceGaussianPosterior(
            mean=mean,
            covariance_cholesky=covariance_cholesky,
        )

        sample = posterior.rsample(
            (4,),
            generator=torch.Generator().manual_seed(42),
        )
        mean_gradient, factor_gradient = torch.autograd.grad(
            sample.sum(), (mean, covariance_cholesky)
        )

        assert torch.isfinite(mean_gradient).all()
        assert torch.isfinite(factor_gradient).all()

    @pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
    def test_properties_preserve_dtype_and_device(self, dtype: torch.dtype) -> None:
        """Derived statistics retain parameter dtype and device."""
        mean = torch.ones(2, 3, dtype=dtype)
        covariance_cholesky = torch.eye(3, dtype=dtype)
        posterior = FullCovarianceGaussianPosterior(
            mean=mean,
            covariance_cholesky=covariance_cholesky,
        )

        for statistic in (posterior.covariance, posterior.second_moment):
            assert statistic.dtype == dtype
            assert statistic.device == mean.device

    @pytest.mark.parametrize("field", ["mean", "covariance_cholesky"])
    def test_rejects_non_tensor_parameters(self, field: str) -> None:
        """Both parameters must be tensors."""
        parameters = {
            "mean": torch.ones(2),
            "covariance_cholesky": torch.eye(2),
        }
        parameters[field] = 1.0  # type: ignore[assignment]

        with pytest.raises(TypeError, match=f"{field} must be a torch.Tensor"):
            FullCovarianceGaussianPosterior(**parameters)  # type: ignore[arg-type]

    def test_rejects_nonfloating_parameters(self) -> None:
        """Gaussian parameters must use a floating-point dtype."""
        with pytest.raises(TypeError, match="mean must be a floating-point tensor"):
            FullCovarianceGaussianPosterior(
                mean=torch.ones(2, dtype=torch.int64),
                covariance_cholesky=torch.eye(2, dtype=torch.int64),
            )

    @pytest.mark.parametrize(
        ("mean", "covariance_cholesky", "match"),
        [
            (torch.tensor(1.0), torch.eye(1), "mean must have at least one"),
            (torch.ones(2), torch.ones(2), "at least two dimensions"),
            (torch.ones(2), torch.ones(2, 3), "must be square"),
            (torch.ones(2), torch.eye(3), "same final dimension"),
            (torch.ones(2, 2), torch.eye(2).expand(3, 2, 2), "must broadcast"),
        ],
    )
    def test_rejects_incompatible_shapes(
        self,
        mean: torch.Tensor,
        covariance_cholesky: torch.Tensor,
        match: str,
    ) -> None:
        """Mean vectors and covariance factors must have compatible dimensions."""
        with pytest.raises(ValueError, match=match):
            FullCovarianceGaussianPosterior(
                mean=mean,
                covariance_cholesky=covariance_cholesky,
            )

    def test_rejects_mismatched_dtypes(self) -> None:
        """Mean vectors and covariance factors must have identical dtypes."""
        with pytest.raises(ValueError, match="identical dtypes"):
            FullCovarianceGaussianPosterior(
                mean=torch.ones(2, dtype=torch.float32),
                covariance_cholesky=torch.eye(2, dtype=torch.float64),
            )

    def test_rejects_mismatched_devices(self) -> None:
        """Mean vectors and covariance factors must reside on the same device."""
        with pytest.raises(ValueError, match="same device"):
            FullCovarianceGaussianPosterior(
                mean=torch.ones(2),
                covariance_cholesky=torch.eye(2, device="meta"),
            )


class TestGammaPosterior:
    """Tests for Gamma posterior parameters and derived statistics."""

    @pytest.mark.parametrize("parameter_shape", [(), (2, 3)])
    def test_construction_preserves_parameters(
        self, parameter_shape: tuple[int, ...]
    ) -> None:
        """Construction retains scalar and batched parameter tensors."""
        shape = torch.full(parameter_shape, 2.0)
        rate = torch.full(parameter_shape, 3.0)

        posterior = GammaPosterior(shape=shape, rate=rate)

        assert posterior.shape is shape
        assert posterior.rate is rate

    def test_properties_match_pytorch_distribution(self) -> None:
        """Derived moments agree with PyTorch's Gamma distribution."""
        shape = torch.tensor([[1.5, 2.0], [3.0, 4.5]], dtype=torch.float64)
        rate = torch.tensor([[0.5, 1.0], [2.0, 3.0]], dtype=torch.float64)
        posterior = GammaPosterior(shape=shape, rate=rate)
        reference = torch.distributions.Gamma(concentration=shape, rate=rate)

        torch.testing.assert_close(posterior.mean, reference.mean)
        torch.testing.assert_close(posterior.variance, reference.variance)
        torch.testing.assert_close(
            posterior.expected_log,
            torch.digamma(shape) - torch.log(rate),
        )

    def test_expected_reciprocal_matches_gamma_moment(self) -> None:
        """The reciprocal moment follows the Gamma shape-rate formula."""
        shape = torch.tensor([2.0, 3.0, 5.0], dtype=torch.float64)
        rate = torch.tensor([1.0, 4.0, 2.0], dtype=torch.float64)
        posterior = GammaPosterior(shape=shape, rate=rate)

        expected = torch.tensor([1.0, 2.0, 0.5], dtype=torch.float64)

        torch.testing.assert_close(posterior.expected_reciprocal, expected)

    def test_expected_reciprocal_is_infinite_when_moment_diverges(self) -> None:
        """Shape parameters at most one have no finite reciprocal moment."""
        posterior = GammaPosterior(
            shape=torch.tensor([0.5, 1.0, 1.5]),
            rate=torch.tensor([2.0, 2.0, 2.0]),
        )

        expected = torch.tensor([torch.inf, torch.inf, 4.0])

        torch.testing.assert_close(posterior.expected_reciprocal, expected)

    def test_properties_preserve_autograd(self) -> None:
        """Derived statistics remain differentiable with finite gradients."""
        shape = torch.tensor([1.5, 2.5], dtype=torch.float64, requires_grad=True)
        rate = torch.tensor([0.75, 1.25], dtype=torch.float64, requires_grad=True)
        posterior = GammaPosterior(shape=shape, rate=rate)

        objective = (
            posterior.mean.sum()
            + posterior.variance.sum()
            + posterior.expected_log.sum()
            + posterior.expected_reciprocal.sum()
        )
        shape_grad, rate_grad = torch.autograd.grad(objective, (shape, rate))

        assert torch.isfinite(shape_grad).all()
        assert torch.isfinite(rate_grad).all()

    def test_sample_prepends_sample_shape_and_detaches(self) -> None:
        """Ordinary draws add leading dimensions without tracking gradients."""
        shape = torch.full((2, 3), 2.0, dtype=torch.float64, requires_grad=True)
        rate = torch.ones(2, 3, dtype=torch.float64, requires_grad=True)
        posterior = GammaPosterior(shape=shape, rate=rate)

        sample = posterior.sample(
            (4, 5),
            generator=torch.Generator().manual_seed(42),
        )

        assert sample.shape == (4, 5, 2, 3)
        assert sample.dtype == shape.dtype
        assert sample.device == shape.device
        assert not sample.requires_grad

    def test_rsample_preserves_autograd(self) -> None:
        """Reparameterized draws remain connected to shape and rate parameters."""
        shape = torch.full((2,), 2.0, dtype=torch.float64, requires_grad=True)
        rate = torch.ones(2, dtype=torch.float64, requires_grad=True)
        posterior = GammaPosterior(shape=shape, rate=rate)

        sample = posterior.rsample(
            (4,),
            generator=torch.Generator().manual_seed(42),
        )
        shape_gradient, rate_gradient = torch.autograd.grad(sample.sum(), (shape, rate))

        assert torch.isfinite(shape_gradient).all()
        assert torch.isfinite(rate_gradient).all()

    @pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
    def test_properties_preserve_dtype_and_device(self, dtype: torch.dtype) -> None:
        """Derived statistics retain parameter dtype and device."""
        shape = torch.tensor([2.0, 3.0], dtype=dtype)
        rate = torch.tensor([1.0, 4.0], dtype=dtype)
        posterior = GammaPosterior(shape=shape, rate=rate)

        for statistic in (
            posterior.mean,
            posterior.variance,
            posterior.expected_log,
            posterior.expected_reciprocal,
        ):
            assert statistic.dtype == dtype
            assert statistic.device == shape.device

    @pytest.mark.parametrize("field", ["shape", "rate"])
    def test_rejects_non_tensor_parameters(self, field: str) -> None:
        """Both parameters must be tensors."""
        parameters = {
            "shape": torch.tensor([2.0]),
            "rate": torch.tensor([3.0]),
        }
        parameters[field] = 1.0  # type: ignore[assignment]

        with pytest.raises(TypeError, match=f"{field} must be a torch.Tensor"):
            GammaPosterior(**parameters)  # type: ignore[arg-type]

    def test_rejects_nonfloating_parameters(self) -> None:
        """Gamma parameters must use a floating-point dtype."""
        with pytest.raises(TypeError, match="shape must be a floating-point tensor"):
            GammaPosterior(
                shape=torch.tensor([2]),
                rate=torch.tensor([3]),
            )

    def test_rejects_mismatched_shapes(self) -> None:
        """Shape and rate tensors must have identical shapes."""
        with pytest.raises(ValueError, match="identical shapes"):
            GammaPosterior(
                shape=torch.ones(2),
                rate=torch.ones(2, 1),
            )

    def test_rejects_mismatched_dtypes(self) -> None:
        """Shape and rate tensors must have identical dtypes."""
        with pytest.raises(ValueError, match="identical dtypes"):
            GammaPosterior(
                shape=torch.ones(2, dtype=torch.float32),
                rate=torch.ones(2, dtype=torch.float64),
            )

    def test_rejects_mismatched_devices(self) -> None:
        """Shape and rate tensors must reside on the same device."""
        with pytest.raises(ValueError, match="same device"):
            GammaPosterior(
                shape=torch.ones(2),
                rate=torch.ones(2, device="meta"),
            )
