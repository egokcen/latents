"""Test hierarchical priors for Gaussian observation models."""

import pytest
import torch

from latents.data import GroupLayout
from latents.observation.gaussian import (
    BayesianGaussianObservationPrior,
    BayesianGaussianObservationSample,
)


def _make_prior(
    *,
    dtype: torch.dtype = torch.float32,
) -> BayesianGaussianObservationPrior:
    """Construct a homogeneous prior for focused tests."""
    return BayesianGaussianObservationPrior.homogeneous(
        group_layout=GroupLayout((4, 2)),
        latent_dim=3,
        ard_shape=1.5,
        ard_rate=2.5,
        offset_precision=3.5,
        noise_precision_shape=4.5,
        noise_precision_rate=5.5,
        dtype=dtype,
    )


def _make_masked_prior(
    *,
    dtype: torch.dtype = torch.float64,
) -> BayesianGaussianObservationPrior:
    """Construct a structured prior with inactive loading blocks."""
    return BayesianGaussianObservationPrior.structured(
        group_layout=GroupLayout((4, 2)),
        ard_shape=torch.full((2, 3), 3.0, dtype=dtype),
        ard_rate=torch.full((2, 3), 2.0, dtype=dtype),
        offset_precision=torch.full((6,), 2.5, dtype=dtype),
        noise_precision_shape=torch.full((6,), 4.0, dtype=dtype),
        noise_precision_rate=torch.full((6,), 3.0, dtype=dtype),
        loading_mask=torch.tensor(
            [[True, False, True], [False, True, True]],
        ),
    )


class TestBayesianGaussianObservationPriorHomogeneous:
    """Tests for constructing a prior from homogeneous scalar hyperparameters."""

    def test_expands_explicit_shapes_and_values(self) -> None:
        """Homogeneous scalars expand across all model dimensions."""
        prior = _make_prior()

        assert prior.ard_shape.shape == (2, 3)
        assert prior.ard_rate.shape == (2, 3)
        assert prior.offset_precision.shape == (6,)
        assert prior.noise_precision_shape.shape == (6,)
        assert prior.noise_precision_rate.shape == (6,)
        assert prior.loading_mask.shape == (2, 3)
        torch.testing.assert_close(
            prior.ard_shape, torch.full_like(prior.ard_shape, 1.5)
        )
        torch.testing.assert_close(prior.ard_rate, torch.full_like(prior.ard_rate, 2.5))
        torch.testing.assert_close(
            prior.offset_precision, torch.full_like(prior.offset_precision, 3.5)
        )
        torch.testing.assert_close(
            prior.noise_precision_shape,
            torch.full_like(prior.noise_precision_shape, 4.5),
        )
        torch.testing.assert_close(
            prior.noise_precision_rate,
            torch.full_like(prior.noise_precision_rate, 5.5),
        )
        assert prior.loading_mask.all()

    def test_derives_dimensions(self) -> None:
        """Materialized dimensions follow the group layout and ARD tensors."""
        prior = _make_prior()

        assert prior.observation_dim == 6
        assert prior.latent_dim == 3

    @pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
    def test_preserves_requested_dtype_and_device(self, dtype: torch.dtype) -> None:
        """All prior tensors use the requested dtype and device."""
        prior = _make_prior(dtype=dtype)

        for parameter in (
            prior.ard_shape,
            prior.ard_rate,
            prior.offset_precision,
            prior.noise_precision_shape,
            prior.noise_precision_rate,
        ):
            assert parameter.dtype == dtype
            assert parameter.device.type == "cpu"
        assert prior.loading_mask.dtype == torch.bool
        assert prior.loading_mask.device.type == "cpu"

    def test_uses_identity_equality(self) -> None:
        """Equivalent prior instances compare by identity."""
        prior = _make_prior()

        assert prior == prior
        assert prior != _make_prior()

    @pytest.mark.parametrize("latent_dim", [0, -1])
    def test_rejects_nonpositive_latent_dimension(self, latent_dim: int) -> None:
        """At least one latent dimension is required."""
        with pytest.raises(ValueError, match="latent_dim must be positive"):
            BayesianGaussianObservationPrior.homogeneous(
                group_layout=GroupLayout((4, 2)),
                latent_dim=latent_dim,
                ard_shape=1.0,
                ard_rate=1.0,
                offset_precision=1.0,
                noise_precision_shape=1.0,
                noise_precision_rate=1.0,
            )

    def test_rejects_noninteger_latent_dimension(self) -> None:
        """Latent dimensionality must be an integer."""
        with pytest.raises(TypeError, match="latent_dim must be an integer"):
            BayesianGaussianObservationPrior.homogeneous(
                group_layout=GroupLayout((4, 2)),
                latent_dim=3.0,  # type: ignore[arg-type]
                ard_shape=1.0,
                ard_rate=1.0,
                offset_precision=1.0,
                noise_precision_shape=1.0,
                noise_precision_rate=1.0,
            )

    @pytest.mark.parametrize(
        "name",
        [
            "ard_shape",
            "ard_rate",
            "offset_precision",
            "noise_precision_shape",
            "noise_precision_rate",
        ],
    )
    @pytest.mark.parametrize("value", [0.0, -1.0, torch.inf])
    def test_rejects_invalid_homogeneous_hyperparameters(
        self,
        name: str,
        value: float,
    ) -> None:
        """Homogeneous hyperparameters must be positive and finite."""
        hyperparameters = {
            "ard_shape": 1.0,
            "ard_rate": 1.0,
            "offset_precision": 1.0,
            "noise_precision_shape": 1.0,
            "noise_precision_rate": 1.0,
        }
        hyperparameters[name] = value

        with pytest.raises(ValueError, match=f"{name} must be positive and finite"):
            BayesianGaussianObservationPrior.homogeneous(
                group_layout=GroupLayout((4, 2)),
                latent_dim=3,
                **hyperparameters,  # type: ignore[arg-type]
            )

    def test_rejects_nonfloating_dtype(self) -> None:
        """Materialized hyperparameters must use a floating-point dtype."""
        with pytest.raises(TypeError, match=r"floating-point torch\.dtype"):
            BayesianGaussianObservationPrior.homogeneous(
                group_layout=GroupLayout((4, 2)),
                latent_dim=3,
                ard_shape=1.0,
                ard_rate=1.0,
                offset_precision=1.0,
                noise_precision_shape=1.0,
                noise_precision_rate=1.0,
                dtype=torch.int64,
            )


class TestBayesianGaussianObservationPriorStructured:
    """Tests for constructing a prior from structured tensor hyperparameters."""

    def test_infinity_notation_normalizes_mask_and_finite_placeholders(self) -> None:
        """Positive-infinite ARD shapes become exact inactive blocks."""
        ard_shape = torch.tensor(
            [[2.0, torch.inf, 4.0], [torch.inf, 5.0, 6.0]],
        )
        ard_rate = torch.tensor(
            [[1.5, 2.5, 3.5], [4.5, 5.5, 6.5]],
        )
        prior = BayesianGaussianObservationPrior.structured(
            group_layout=GroupLayout((4, 2)),
            ard_shape=ard_shape,
            ard_rate=ard_rate,
            offset_precision=torch.full((6,), 2.0),
            noise_precision_shape=torch.full((6,), 3.0),
            noise_precision_rate=torch.full((6,), 4.0),
        )
        expected_mask = torch.tensor([[True, False, True], [False, True, True]])

        torch.testing.assert_close(
            prior.ard_shape,
            torch.tensor([[2.0, 1.0, 4.0], [1.0, 5.0, 6.0]]),
        )
        torch.testing.assert_close(
            prior.ard_rate,
            torch.tensor([[1.5, 1.0, 3.5], [1.0, 5.5, 6.5]]),
        )
        assert torch.equal(prior.loading_mask, expected_mask)
        assert torch.isfinite(prior.ard_shape).all()
        assert torch.isfinite(prior.ard_rate).all()

    def test_explicit_mask_combines_with_infinity_notation(self) -> None:
        """Either structural representation can deactivate a loading block."""
        ard_shape = torch.tensor(
            [[2.0, torch.inf, 4.0], [3.0, 5.0, 6.0]],
        )
        explicit_mask = torch.tensor(
            [[True, True, True], [False, True, True]],
        )
        prior = BayesianGaussianObservationPrior.structured(
            group_layout=GroupLayout((4, 2)),
            ard_shape=ard_shape,
            ard_rate=torch.full((2, 3), 2.0),
            offset_precision=torch.full((6,), 2.0),
            noise_precision_shape=torch.full((6,), 3.0),
            noise_precision_rate=torch.full((6,), 4.0),
            loading_mask=explicit_mask,
        )
        expected_mask = torch.tensor(
            [[True, False, True], [False, True, True]],
        )

        assert torch.equal(prior.loading_mask, expected_mask)
        torch.testing.assert_close(
            prior.ard_shape,
            torch.tensor([[2.0, 1.0, 4.0], [1.0, 5.0, 6.0]]),
        )
        torch.testing.assert_close(
            prior.ard_rate,
            torch.tensor([[2.0, 1.0, 2.0], [1.0, 2.0, 2.0]]),
        )

    def test_masking_preserves_active_gradients_and_zeros_inactive_gradients(
        self,
    ) -> None:
        """Materialization retains differentiability only for active entries."""
        ard_shape = torch.tensor(
            [[2.0, torch.inf, 4.0], [3.0, 5.0, 6.0]],
            dtype=torch.float64,
            requires_grad=True,
        )
        ard_rate = torch.full((2, 3), 2.0, dtype=torch.float64, requires_grad=True)
        prior = BayesianGaussianObservationPrior.structured(
            group_layout=GroupLayout((4, 2)),
            ard_shape=ard_shape,
            ard_rate=ard_rate,
            offset_precision=torch.full((6,), 2.0, dtype=torch.float64),
            noise_precision_shape=torch.full((6,), 3.0, dtype=torch.float64),
            noise_precision_rate=torch.full((6,), 4.0, dtype=torch.float64),
        )

        shape_gradient, rate_gradient = torch.autograd.grad(
            prior.ard_shape.sum() + prior.ard_rate.sum(),
            (ard_shape, ard_rate),
        )
        expected_gradient = prior.loading_mask.to(torch.float64)

        torch.testing.assert_close(shape_gradient, expected_gradient)
        torch.testing.assert_close(rate_gradient, expected_gradient)

    @pytest.mark.parametrize(
        ("loading_mask", "exception", "match"),
        [
            (1.0, TypeError, r"loading_mask must be a torch\.Tensor"),
            (torch.ones(2, 3), TypeError, "Boolean dtype"),
            (torch.ones(2, 2, dtype=torch.bool), ValueError, "identical shapes"),
            (
                torch.ones(2, 3, dtype=torch.bool, device="meta"),
                ValueError,
                "same device",
            ),
        ],
    )
    def test_rejects_invalid_loading_mask(
        self,
        loading_mask: object,
        exception: type[Exception],
        match: str,
    ) -> None:
        """Explicit masks must match the ARD structure and tensor placement."""
        with pytest.raises(exception, match=match):
            BayesianGaussianObservationPrior.structured(
                group_layout=GroupLayout((4, 2)),
                ard_shape=torch.ones(2, 3),
                ard_rate=torch.ones(2, 3),
                offset_precision=torch.ones(6),
                noise_precision_shape=torch.ones(6),
                noise_precision_rate=torch.ones(6),
                loading_mask=loading_mask,  # type: ignore[arg-type]
            )


class TestBayesianGaussianObservationPriorSampling:
    """Tests for hierarchical draws from Gaussian observation priors."""

    @pytest.mark.parametrize("sample_shape", [(), (4,), (2, 3)])
    def test_rsample_draws_complete_batched_parameters(
        self,
        sample_shape: tuple[int, ...],
    ) -> None:
        """Requested draw dimensions lead every sampled parameter tensor."""
        prior = _make_prior(dtype=torch.float64)

        sample = prior.rsample(
            sample_shape,
            generator=torch.Generator().manual_seed(42),
        )

        assert isinstance(sample, BayesianGaussianObservationSample)
        assert sample.group_layout is prior.group_layout
        assert sample.loading_mask is prior.loading_mask
        assert sample.batch_shape == torch.Size(sample_shape)
        assert sample.params.loading.shape == (*sample_shape, 6, 3)
        assert sample.params.offset.shape == (*sample_shape, 6)
        assert sample.params.noise_precision.shape == (*sample_shape, 6)
        assert sample.ard.shape == (*sample_shape, 2, 3)
        assert sample.params.loading.dtype == torch.float64
        assert sample.params.loading.device.type == "cpu"

    def test_sampling_with_seeded_generators_is_reproducible(self) -> None:
        """Equivalent local generator states reproduce every component draw."""
        prior = _make_prior()

        sample_1 = prior.sample(
            (5,),
            generator=torch.Generator().manual_seed(42),
        )
        sample_2 = prior.sample(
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

    def test_draws_respect_support_and_structural_mask(self) -> None:
        """Positive variables and exact inactive-block conventions are preserved."""
        prior = _make_masked_prior()
        sample = prior.rsample(
            (4,),
            generator=torch.Generator().manual_seed(42),
        )
        observation_mask = sample.observation_loading_mask.unsqueeze(0).expand(
            sample.params.loading.shape
        )
        ard_mask = sample.loading_mask.unsqueeze(0).expand(sample.ard.shape)

        assert torch.all(sample.ard[ard_mask] > 0)
        assert torch.all(sample.ard[~ard_mask] == 1)
        assert torch.all(sample.params.noise_precision > 0)
        assert torch.count_nonzero(sample.params.loading[~observation_mask]) == 0

    def test_loadings_have_unit_gaussian_conditional_noise(self) -> None:
        """ARD-standardized loadings follow their unit Gaussian base noise."""
        prior = _make_prior(dtype=torch.float64)
        sample = prior.rsample(
            (10_000,),
            generator=torch.Generator().manual_seed(42),
        )

        # Repeat each sampled group precision across its observation rows so the
        # standardization reverses the conditional loading scale.
        # ard: (n_draws, n_groups, latent_dim)
        #     -> loading_precision: (n_draws, observation_dim, latent_dim)
        loading_precision = torch.cat(
            tuple(
                sample.ard[:, group_index : group_index + 1].expand(
                    -1,
                    group_dim,
                    -1,
                )
                for group_index, group_dim in enumerate(prior.group_layout.dims)
            ),
            dim=1,
        )
        standardized_loading = sample.params.loading * loading_precision.sqrt()

        # Check each group separately so a mistaken group-to-row mapping cannot
        # disappear through aggregation across the complete loading matrix.
        for group_slice in prior.group_layout.slices:
            group_loading = standardized_loading[:, group_slice]
            # The smaller group supplies 20,000 values per latent. Its mean
            # standard error is about 0.007, so 0.03 allows over four standard
            # errors.
            torch.testing.assert_close(
                group_loading.mean(dim=(0, 1)),
                torch.zeros(prior.latent_dim, dtype=torch.float64),
                rtol=0,
                atol=0.03,
            )
            # The corresponding variance estimate has standard error about 0.01,
            # so 0.04 provides the same conservative four-standard-error margin.
            torch.testing.assert_close(
                group_loading.var(dim=(0, 1), correction=0),
                torch.ones(prior.latent_dim, dtype=torch.float64),
                rtol=0,
                atol=0.04,
            )

    def test_sample_detaches_every_component(self) -> None:
        """Ordinary sampling does not retain prior gradient paths."""
        prior = _make_prior(dtype=torch.float64)
        for parameter in (
            prior.ard_shape,
            prior.ard_rate,
            prior.offset_precision,
            prior.noise_precision_shape,
            prior.noise_precision_rate,
        ):
            parameter.requires_grad_()

        sample = prior.sample(
            (2,),
            generator=torch.Generator().manual_seed(42),
        )

        assert not sample.params.loading.requires_grad
        assert not sample.params.offset.requires_grad
        assert not sample.params.noise_precision.requires_grad
        assert not sample.ard.requires_grad

    def test_rsample_preserves_only_active_hyperparameter_gradients(self) -> None:
        """Reparameterized draws exclude inactive structured hyperparameters."""
        ard_shape = torch.full((2, 3), 3.0, dtype=torch.float64, requires_grad=True)
        ard_rate = torch.full((2, 3), 2.0, dtype=torch.float64, requires_grad=True)
        offset_precision = torch.full(
            (6,), 2.5, dtype=torch.float64, requires_grad=True
        )
        noise_shape = torch.full((6,), 4.0, dtype=torch.float64, requires_grad=True)
        noise_rate = torch.full((6,), 3.0, dtype=torch.float64, requires_grad=True)
        loading_mask = torch.tensor(
            [[True, False, True], [False, True, True]],
        )
        prior = BayesianGaussianObservationPrior.structured(
            group_layout=GroupLayout((4, 2)),
            ard_shape=ard_shape,
            ard_rate=ard_rate,
            offset_precision=offset_precision,
            noise_precision_shape=noise_shape,
            noise_precision_rate=noise_rate,
            loading_mask=loading_mask,
        )

        sample = prior.rsample(
            (4,),
            generator=torch.Generator().manual_seed(42),
        )
        source_parameters = (
            ard_shape,
            ard_rate,
            offset_precision,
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

        assert all(torch.isfinite(gradient).all() for gradient in gradients)
        assert torch.count_nonzero(gradients[0][~loading_mask]) == 0
        assert torch.count_nonzero(gradients[1][~loading_mask]) == 0
        assert torch.count_nonzero(gradients[0][loading_mask]) > 0
        assert torch.count_nonzero(gradients[1][loading_mask]) > 0
        assert all(torch.count_nonzero(gradient) > 0 for gradient in gradients[2:])


class TestBayesianGaussianObservationPriorStructure:
    """Tests for invariants of prior tensors."""

    def test_rejects_invalid_layout(self) -> None:
        """The prior must carry validated group metadata."""
        prior = _make_prior()

        with pytest.raises(TypeError, match="group_layout must be a GroupLayout"):
            BayesianGaussianObservationPrior(
                group_layout=(4, 2),  # type: ignore[arg-type]
                ard_shape=prior.ard_shape,
                ard_rate=prior.ard_rate,
                offset_precision=prior.offset_precision,
                noise_precision_shape=prior.noise_precision_shape,
                noise_precision_rate=prior.noise_precision_rate,
                loading_mask=prior.loading_mask,
            )

    @pytest.mark.parametrize(
        ("field", "value", "match"),
        [
            ("ard_shape", torch.ones(3), "ard_shape must have shape"),
            ("ard_shape", torch.ones(3, 2), "ard_shape must have shape"),
            ("ard_shape", torch.ones(2, 0), "at least one latent dimension"),
            ("ard_rate", torch.ones(2, 2), "identical shapes"),
            ("offset_precision", torch.ones(5), "observation_dim"),
            ("noise_precision_shape", torch.ones(5), "observation_dim"),
            ("noise_precision_rate", torch.ones(5), "observation_dim"),
            ("loading_mask", torch.ones(2, 2, dtype=torch.bool), "identical shapes"),
        ],
    )
    def test_rejects_incompatible_shapes(
        self,
        field: str,
        value: torch.Tensor,
        match: str,
    ) -> None:
        """Prior tensors must match their model dimensions."""
        prior = _make_prior()
        parameters = {
            "group_layout": prior.group_layout,
            "ard_shape": prior.ard_shape,
            "ard_rate": prior.ard_rate,
            "offset_precision": prior.offset_precision,
            "noise_precision_shape": prior.noise_precision_shape,
            "noise_precision_rate": prior.noise_precision_rate,
            "loading_mask": prior.loading_mask,
        }
        parameters[field] = value

        with pytest.raises(ValueError, match=match):
            BayesianGaussianObservationPrior(**parameters)  # type: ignore[arg-type]

    def test_rejects_mismatched_dtype(self) -> None:
        """Floating-point prior tensors must have one dtype."""
        prior = _make_prior()

        with pytest.raises(ValueError, match="identical dtypes"):
            BayesianGaussianObservationPrior(
                group_layout=prior.group_layout,
                ard_shape=prior.ard_shape,
                ard_rate=prior.ard_rate.to(torch.float64),
                offset_precision=prior.offset_precision,
                noise_precision_shape=prior.noise_precision_shape,
                noise_precision_rate=prior.noise_precision_rate,
                loading_mask=prior.loading_mask,
            )

    def test_rejects_mismatched_device(self) -> None:
        """Prior tensors must reside on one device."""
        prior = _make_prior()

        with pytest.raises(ValueError, match="same device"):
            BayesianGaussianObservationPrior(
                group_layout=prior.group_layout,
                ard_shape=prior.ard_shape,
                ard_rate=prior.ard_rate.to("meta"),
                offset_precision=prior.offset_precision,
                noise_precision_shape=prior.noise_precision_shape,
                noise_precision_rate=prior.noise_precision_rate,
                loading_mask=prior.loading_mask,
            )
