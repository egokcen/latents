"""Test concrete Gaussian observation parameters."""

import pytest
import torch

from latents.data import GroupLayout
from latents.observation.gaussian import (
    BayesianGaussianObservationSample,
    GaussianObservationParams,
    adjust_signal_to_noise_ratio,
)


def _make_params(
    *,
    observation_dim: int = 5,
    latent_dim: int = 2,
    batch_shape: tuple[int, ...] = (),
    dtype: torch.dtype = torch.float32,
) -> GaussianObservationParams:
    """Construct valid parameters for focused tests."""
    return GaussianObservationParams(
        loading=torch.zeros(*batch_shape, observation_dim, latent_dim, dtype=dtype),
        offset=torch.ones(*batch_shape, observation_dim, dtype=dtype),
        noise_precision=torch.full((*batch_shape, observation_dim), 2.0, dtype=dtype),
    )


def _make_bayesian_sample(
    *,
    batch_shape: tuple[int, ...] = (),
    dtype: torch.dtype = torch.float32,
) -> BayesianGaussianObservationSample:
    """Construct a masked Bayesian parameter sample for focused tests."""
    return BayesianGaussianObservationSample(
        group_layout=GroupLayout((2, 1)),
        params=GaussianObservationParams(
            loading=torch.ones(*batch_shape, 3, 2, dtype=dtype),
            offset=torch.zeros(*batch_shape, 3, dtype=dtype),
            noise_precision=torch.ones(*batch_shape, 3, dtype=dtype),
        ),
        ard=torch.full((*batch_shape, 2, 2), 2.0, dtype=dtype),
        loading_mask=torch.tensor([[True, False], [False, True]]),
    )


def _compute_groupwise_signal_to_noise_ratio(
    sample: BayesianGaussianObservationSample,
) -> torch.Tensor:
    """Compute groupwise ratios independently for adjustment tests."""
    ratios = []
    for group_slice in sample.group_layout.slices:
        loading = sample.params.loading[..., group_slice, :]
        precision = sample.params.noise_precision[..., group_slice]
        ratios.append(
            loading.square().sum(dim=(-2, -1)) / precision.reciprocal().sum(dim=-1)
        )
    return torch.stack(ratios, dim=-1)


class TestGaussianObservationParams:
    """Tests for Gaussian observation parameter structure."""

    def test_construction_preserves_parameters(self) -> None:
        """Construction retains parameter tensors without copying them."""
        loading = torch.zeros(5, 2)
        offset = torch.ones(5)
        noise_precision = torch.full((5,), 2.0)

        params = GaussianObservationParams(
            loading=loading,
            offset=offset,
            noise_precision=noise_precision,
        )

        assert params.loading is loading
        assert params.offset is offset
        assert params.noise_precision is noise_precision

    def test_dimensions_are_derived_from_loading(self) -> None:
        """Observation and latent dimensionalities follow the loading shape."""
        params = _make_params(observation_dim=7, latent_dim=3)

        assert params.observation_dim == 7
        assert params.latent_dim == 3

    @pytest.mark.parametrize("batch_shape", [(), (4,), (2, 3)])
    def test_batch_shape_is_derived_from_loading(
        self, batch_shape: tuple[int, ...]
    ) -> None:
        """Leading parameter dimensions define the shared batch shape."""
        params = _make_params(batch_shape=batch_shape)

        assert params.batch_shape == torch.Size(batch_shape)

    def test_uses_identity_equality(self) -> None:
        """Equivalent parameter instances compare by identity."""
        params = _make_params()

        assert params == params
        assert params != _make_params()

    def test_construction_preserves_autograd(self) -> None:
        """Construction retains gradient connectivity for every parameter."""
        loading = torch.zeros(5, 2, requires_grad=True)
        offset = torch.ones(5, requires_grad=True)
        noise_precision = torch.full((5,), 2.0, requires_grad=True)
        params = GaussianObservationParams(
            loading=loading,
            offset=offset,
            noise_precision=noise_precision,
        )

        objective = (
            params.loading.sum() + params.offset.sum() + params.noise_precision.sum()
        )
        gradients = torch.autograd.grad(
            objective,
            (loading, offset, noise_precision),
        )

        assert all(torch.isfinite(gradient).all() for gradient in gradients)

    @pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
    def test_parameters_preserve_dtype_and_device(self, dtype: torch.dtype) -> None:
        """All parameters retain their shared dtype and device."""
        params = _make_params(dtype=dtype)

        for parameter in (
            params.loading,
            params.offset,
            params.noise_precision,
        ):
            assert parameter.dtype == dtype
            assert parameter.device.type == "cpu"

    @pytest.mark.parametrize("field", ["loading", "offset", "noise_precision"])
    def test_rejects_non_tensor_parameters(self, field: str) -> None:
        """Every parameter must be a tensor."""
        parameters = {
            "loading": torch.zeros(5, 2),
            "offset": torch.ones(5),
            "noise_precision": torch.full((5,), 2.0),
        }
        parameters[field] = 1.0  # type: ignore[assignment]

        with pytest.raises(TypeError, match=f"{field} must be a torch.Tensor"):
            GaussianObservationParams(**parameters)  # type: ignore[arg-type]

    @pytest.mark.parametrize("field", ["loading", "offset", "noise_precision"])
    def test_rejects_nonfloating_parameters(self, field: str) -> None:
        """Every parameter must use a floating-point dtype."""
        parameters = {
            "loading": torch.zeros(5, 2),
            "offset": torch.ones(5),
            "noise_precision": torch.full((5,), 2.0),
        }
        parameters[field] = parameters[field].to(torch.int64)

        with pytest.raises(TypeError, match=f"{field} must be a floating-point tensor"):
            GaussianObservationParams(**parameters)

    @pytest.mark.parametrize(
        ("field", "value", "match"),
        [
            ("loading", torch.zeros(5), "loading must have shape"),
            ("offset", torch.tensor(1.0), "offset must have shape"),
            (
                "noise_precision",
                torch.tensor(1.0),
                "noise_precision must have shape",
            ),
            ("loading", torch.zeros(0, 2), "loading dimensions must be positive"),
            ("loading", torch.zeros(5, 0), "loading dimensions must be positive"),
        ],
    )
    def test_rejects_invalid_parameter_dimensions(
        self,
        field: str,
        value: torch.Tensor,
        match: str,
    ) -> None:
        """Parameters must have nonempty dimensions prescribed by the model."""
        parameters = {
            "loading": torch.zeros(5, 2),
            "offset": torch.ones(5),
            "noise_precision": torch.full((5,), 2.0),
        }
        parameters[field] = value

        with pytest.raises(ValueError, match=match):
            GaussianObservationParams(**parameters)

    @pytest.mark.parametrize("field", ["offset", "noise_precision"])
    def test_rejects_mismatched_batch_shapes(self, field: str) -> None:
        """All parameters must share the loading matrix batch shape."""
        parameters = {
            "loading": torch.zeros(2, 5, 3),
            "offset": torch.ones(2, 5),
            "noise_precision": torch.ones(2, 5),
        }
        parameters[field] = torch.ones(3, 5)

        with pytest.raises(ValueError, match="identical batch shapes"):
            GaussianObservationParams(**parameters)

    @pytest.mark.parametrize("field", ["offset", "noise_precision"])
    def test_rejects_mismatched_observation_dimensions(self, field: str) -> None:
        """All parameters must describe the same observation dimension."""
        parameters = {
            "loading": torch.zeros(5, 2),
            "offset": torch.ones(5),
            "noise_precision": torch.full((5,), 2.0),
        }
        parameters[field] = torch.ones(4)

        with pytest.raises(ValueError, match="same observation dimension"):
            GaussianObservationParams(**parameters)

    @pytest.mark.parametrize("field", ["offset", "noise_precision"])
    def test_rejects_mismatched_dtypes(self, field: str) -> None:
        """All parameters must have the loading matrix dtype."""
        parameters = {
            "loading": torch.zeros(5, 2, dtype=torch.float32),
            "offset": torch.ones(5, dtype=torch.float32),
            "noise_precision": torch.full((5,), 2.0, dtype=torch.float32),
        }
        parameters[field] = parameters[field].to(torch.float64)

        with pytest.raises(ValueError, match="identical dtypes"):
            GaussianObservationParams(**parameters)

    @pytest.mark.parametrize("field", ["offset", "noise_precision"])
    def test_rejects_mismatched_devices(self, field: str) -> None:
        """All parameters must reside on the loading matrix device."""
        parameters = {
            "loading": torch.zeros(5, 2),
            "offset": torch.ones(5),
            "noise_precision": torch.full((5,), 2.0),
        }
        parameters[field] = parameters[field].to("meta")

        with pytest.raises(ValueError, match="same device"):
            GaussianObservationParams(**parameters)


class TestBayesianGaussianObservationSample:
    """Tests for complete Bayesian observation-parameter samples."""

    @pytest.mark.parametrize("batch_shape", [(), (4,), (2, 3)])
    def test_derives_dimensions_and_normalizes_inactive_blocks(
        self,
        batch_shape: tuple[int, ...],
    ) -> None:
        """Structural metadata and inactive values remain explicit."""
        sample = _make_bayesian_sample(batch_shape=batch_shape)
        observation_mask = sample.observation_loading_mask.reshape(
            *((1,) * len(batch_shape)),
            sample.observation_dim,
            sample.latent_dim,
        ).expand(sample.params.loading.shape)
        ard_mask = sample.loading_mask.reshape(
            *((1,) * len(batch_shape)),
            sample.group_layout.n_groups,
            sample.latent_dim,
        ).expand(sample.ard.shape)

        assert sample.batch_shape == torch.Size(batch_shape)
        assert sample.observation_dim == 3
        assert sample.latent_dim == 2
        assert torch.count_nonzero(sample.params.loading[~observation_mask]) == 0
        assert torch.all(sample.ard[~ard_mask] == 1)
        assert torch.all(sample.ard[ard_mask] == 2)

    def test_uses_identity_equality(self) -> None:
        """Equivalent parameter samples compare by identity."""
        sample = _make_bayesian_sample()

        assert sample == sample
        assert sample != _make_bayesian_sample()

    def test_masking_preserves_only_active_gradients(self) -> None:
        """Inactive loading and ARD inputs have no path to sampled values."""
        loading = torch.ones(3, 2, dtype=torch.float64, requires_grad=True)
        ard = torch.full((2, 2), 2.0, dtype=torch.float64, requires_grad=True)
        sample = BayesianGaussianObservationSample(
            group_layout=GroupLayout((2, 1)),
            params=GaussianObservationParams(
                loading=loading,
                offset=torch.zeros(3, dtype=torch.float64),
                noise_precision=torch.ones(3, dtype=torch.float64),
            ),
            ard=ard,
            loading_mask=torch.tensor([[True, False], [False, True]]),
        )

        loading_gradient, ard_gradient = torch.autograd.grad(
            sample.params.loading.sum() + sample.ard.sum(),
            (loading, ard),
        )
        observation_mask = sample.observation_loading_mask

        assert torch.count_nonzero(loading_gradient[~observation_mask]) == 0
        assert torch.all(loading_gradient[observation_mask] != 0)
        assert torch.count_nonzero(ard_gradient[~sample.loading_mask]) == 0
        assert torch.all(ard_gradient[sample.loading_mask] != 0)

    @pytest.mark.parametrize(
        ("field", "value", "match"),
        [
            ("group_layout", (2, 1), "group_layout must be a GroupLayout"),
            ("params", object(), "params must be a GaussianObservationParams"),
            ("ard", 1.0, "ard must be a torch.Tensor"),
            ("loading_mask", 1.0, "loading_mask must be a torch.Tensor"),
        ],
    )
    def test_rejects_invalid_field_types(
        self,
        field: str,
        value: object,
        match: str,
    ) -> None:
        """Every field must contain its prescribed value type."""
        sample = _make_bayesian_sample()
        fields = {
            "group_layout": sample.group_layout,
            "params": sample.params,
            "ard": sample.ard,
            "loading_mask": sample.loading_mask,
        }
        fields[field] = value

        with pytest.raises(TypeError, match=match):
            BayesianGaussianObservationSample(**fields)  # type: ignore[arg-type]

    @pytest.mark.parametrize(
        ("field", "value", "match"),
        [
            ("ard", torch.ones(2, 2, 2), "ard must have shape"),
            (
                "loading_mask",
                torch.ones(3, 2, dtype=torch.bool),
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
        """ARD and mask shapes must follow the concrete parameters."""
        sample = _make_bayesian_sample(batch_shape=(4,))
        fields = {
            "group_layout": sample.group_layout,
            "params": sample.params,
            "ard": sample.ard,
            "loading_mask": sample.loading_mask,
        }
        fields[field] = value

        with pytest.raises(ValueError, match=match):
            BayesianGaussianObservationSample(**fields)

    def test_rejects_layout_with_incompatible_observation_dimension(self) -> None:
        """The group layout must partition the concrete observation parameters."""
        sample = _make_bayesian_sample()

        with pytest.raises(ValueError, match="same observation dimension"):
            BayesianGaussianObservationSample(
                group_layout=GroupLayout((2, 2)),
                params=sample.params,
                ard=torch.ones(2, 2),
                loading_mask=sample.loading_mask,
            )

    def test_rejects_nonfloating_ard(self) -> None:
        """ARD samples must use a floating-point dtype."""
        sample = _make_bayesian_sample()

        with pytest.raises(TypeError, match="ard must be a floating-point tensor"):
            BayesianGaussianObservationSample(
                group_layout=sample.group_layout,
                params=sample.params,
                ard=sample.ard.to(torch.int64),
                loading_mask=sample.loading_mask,
            )

    def test_rejects_non_boolean_mask(self) -> None:
        """The structural loading mask must have Boolean dtype."""
        sample = _make_bayesian_sample()

        with pytest.raises(TypeError, match="loading_mask must have Boolean dtype"):
            BayesianGaussianObservationSample(
                group_layout=sample.group_layout,
                params=sample.params,
                ard=sample.ard,
                loading_mask=sample.loading_mask.to(torch.float32),
            )

    @pytest.mark.parametrize("field", ["ard", "loading_mask"])
    def test_rejects_mismatched_devices(self, field: str) -> None:
        """Every tensor must reside on the concrete parameter device."""
        sample = _make_bayesian_sample()
        fields = {
            "group_layout": sample.group_layout,
            "params": sample.params,
            "ard": sample.ard,
            "loading_mask": sample.loading_mask,
        }
        fields[field] = fields[field].to("meta")

        with pytest.raises(ValueError, match="same device"):
            BayesianGaussianObservationSample(**fields)

    def test_rejects_mismatched_dtype(self) -> None:
        """ARD values and concrete parameters must share one dtype."""
        sample = _make_bayesian_sample()

        with pytest.raises(ValueError, match="identical dtypes"):
            BayesianGaussianObservationSample(
                group_layout=sample.group_layout,
                params=sample.params,
                ard=sample.ard.to(torch.float64),
                loading_mask=sample.loading_mask,
            )


class TestAdjustSignalToNoiseRatio:
    """Tests for adjusting groupwise observation signal-to-noise ratios."""

    def test_scalar_target_applies_to_every_group(self) -> None:
        """A Python float signal-to-noise ratio is shared across groups."""
        sample = _make_bayesian_sample(dtype=torch.float64)

        adjusted = adjust_signal_to_noise_ratio(sample, target=5.0)

        expected = torch.full((sample.group_layout.n_groups,), 5.0, dtype=torch.float64)
        torch.testing.assert_close(
            _compute_groupwise_signal_to_noise_ratio(adjusted),
            expected,
        )

    def test_groupwise_target_sets_distinct_ratios(self) -> None:
        """A group vector specifies a signal-to-noise ratio for each group."""
        sample = _make_bayesian_sample(dtype=torch.float64)
        target = torch.tensor([2.0, 7.0], dtype=torch.float64)

        adjusted = adjust_signal_to_noise_ratio(sample, target=target)

        torch.testing.assert_close(
            _compute_groupwise_signal_to_noise_ratio(adjusted),
            target,
        )

    def test_scalar_tensor_target_applies_to_every_group(self) -> None:
        """A scalar tensor signal-to-noise ratio is shared across groups."""
        sample = _make_bayesian_sample(dtype=torch.float64)
        target = torch.tensor(3.0, dtype=torch.float64)

        adjusted = adjust_signal_to_noise_ratio(sample, target=target)

        torch.testing.assert_close(
            _compute_groupwise_signal_to_noise_ratio(adjusted),
            target.expand(sample.group_layout.n_groups),
        )

    def test_batched_target_sets_each_parameter_draw_independently(self) -> None:
        """A full signal-to-noise ratio tensor controls every draw and group."""
        sample = _make_bayesian_sample(batch_shape=(2, 3), dtype=torch.float64)
        target = torch.arange(1, 13, dtype=torch.float64).reshape(2, 3, 2)

        adjusted = adjust_signal_to_noise_ratio(sample, target=target)

        assert adjusted.batch_shape == sample.batch_shape
        torch.testing.assert_close(
            _compute_groupwise_signal_to_noise_ratio(adjusted),
            target,
        )

    def test_group_target_broadcasts_across_parameter_draws(self) -> None:
        """A group vector is shared across all batched parameter draws."""
        sample = _make_bayesian_sample(batch_shape=(4,), dtype=torch.float64)
        target = torch.tensor([3.0, 6.0], dtype=torch.float64)

        adjusted = adjust_signal_to_noise_ratio(sample, target=target)

        torch.testing.assert_close(
            _compute_groupwise_signal_to_noise_ratio(adjusted),
            target.expand(4, -1),
        )

    def test_preserves_relative_precisions_within_each_group(self) -> None:
        """Groupwise rescaling does not homogenize observation noise levels."""
        sample = _make_bayesian_sample(dtype=torch.float64)
        params = GaussianObservationParams(
            loading=sample.params.loading,
            offset=sample.params.offset,
            noise_precision=torch.tensor([1.0, 4.0, 2.0], dtype=torch.float64),
        )
        sample = BayesianGaussianObservationSample(
            group_layout=sample.group_layout,
            params=params,
            ard=sample.ard,
            loading_mask=sample.loading_mask,
        )

        adjusted = adjust_signal_to_noise_ratio(sample, target=5.0)

        original_ratio = (
            sample.params.noise_precision[0] / sample.params.noise_precision[1]
        )
        adjusted_ratio = (
            adjusted.params.noise_precision[0] / adjusted.params.noise_precision[1]
        )
        torch.testing.assert_close(adjusted_ratio, original_ratio)

    def test_returns_new_sample_without_changing_other_values(self) -> None:
        """Adjustment leaves the input and all non-precision values unchanged."""
        sample = _make_bayesian_sample(dtype=torch.float64)
        precision_before = sample.params.noise_precision.clone()

        adjusted = adjust_signal_to_noise_ratio(sample, target=5.0)

        assert adjusted is not sample
        torch.testing.assert_close(sample.params.noise_precision, precision_before)
        torch.testing.assert_close(adjusted.params.loading, sample.params.loading)
        torch.testing.assert_close(adjusted.params.offset, sample.params.offset)
        torch.testing.assert_close(adjusted.ard, sample.ard)
        assert torch.equal(adjusted.loading_mask, sample.loading_mask)

    def test_preserves_autograd(self) -> None:
        """Adjusted precisions retain all differentiable input connections."""
        loading = torch.ones(3, 2, dtype=torch.float64, requires_grad=True)
        raw_precision = torch.tensor(
            [0.0, 0.7, -0.2],
            dtype=torch.float64,
            requires_grad=True,
        )
        target = torch.tensor(
            [2.0, 4.0],
            dtype=torch.float64,
            requires_grad=True,
        )
        sample = BayesianGaussianObservationSample(
            group_layout=GroupLayout((2, 1)),
            params=GaussianObservationParams(
                loading=loading,
                offset=torch.zeros(3, dtype=torch.float64),
                noise_precision=raw_precision.exp(),
            ),
            ard=torch.ones(2, 2, dtype=torch.float64),
            loading_mask=torch.ones(2, 2, dtype=torch.bool),
        )

        adjusted = adjust_signal_to_noise_ratio(sample, target=target)
        gradients = torch.autograd.grad(
            adjusted.params.noise_precision.sum(),
            (loading, raw_precision, target),
        )

        assert all(torch.isfinite(gradient).all() for gradient in gradients)
        assert all(torch.count_nonzero(gradient) > 0 for gradient in gradients)

    @pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
    def test_preserves_dtype_and_device(self, dtype: torch.dtype) -> None:
        """Adjusted parameters retain the sample's dtype and device."""
        sample = _make_bayesian_sample(dtype=dtype)

        adjusted = adjust_signal_to_noise_ratio(sample, target=5.0)

        assert adjusted.params.noise_precision.dtype == dtype
        assert adjusted.params.noise_precision.device == sample.params.loading.device

    def test_rejects_invalid_sample(self) -> None:
        """Adjustment requires a complete Bayesian parameter sample."""
        with pytest.raises(TypeError, match="BayesianGaussianObservationSample"):
            adjust_signal_to_noise_ratio(object(), target=5.0)  # type: ignore[arg-type]

    @pytest.mark.parametrize("target", [5, [5.0, 5.0]])
    def test_rejects_invalid_target_type(self, target: object) -> None:
        """Signal-to-noise ratio targets must be Python floats or tensors."""
        with pytest.raises(TypeError, match=r"float or torch\.Tensor"):
            adjust_signal_to_noise_ratio(
                _make_bayesian_sample(),
                target=target,  # type: ignore[arg-type]
            )

    @pytest.mark.parametrize("target", [0.0, -1.0, float("inf"), float("nan")])
    def test_rejects_invalid_float_target(self, target: float) -> None:
        """Python float signal-to-noise ratios must be positive and finite."""
        with pytest.raises(ValueError, match="positive and finite"):
            adjust_signal_to_noise_ratio(_make_bayesian_sample(), target=target)

    def test_rejects_nonfloating_tensor_target(self) -> None:
        """Tensor signal-to-noise ratio targets must use a floating-point dtype."""
        with pytest.raises(TypeError, match="floating-point tensor"):
            adjust_signal_to_noise_ratio(
                _make_bayesian_sample(),
                target=torch.ones(2, dtype=torch.int64),
            )

    @pytest.mark.parametrize("shape", [(1,), (2, 1), (3, 2)])
    def test_rejects_incompatible_target_shape(self, shape: tuple[int, ...]) -> None:
        """Tensor signal-to-noise ratio targets use a documented shape."""
        sample = _make_bayesian_sample(batch_shape=(2,))

        with pytest.raises(ValueError, match="target must have shape"):
            adjust_signal_to_noise_ratio(sample, target=torch.ones(shape))

    def test_rejects_mismatched_target_dtype(self) -> None:
        """Tensor signal-to-noise ratios must share the parameter dtype."""
        with pytest.raises(ValueError, match="identical dtypes"):
            adjust_signal_to_noise_ratio(
                _make_bayesian_sample(dtype=torch.float32),
                target=torch.ones(2, dtype=torch.float64),
            )

    def test_rejects_mismatched_target_device(self) -> None:
        """Tensor signal-to-noise ratios must share the parameter device."""
        with pytest.raises(ValueError, match="same device"):
            adjust_signal_to_noise_ratio(
                _make_bayesian_sample(),
                target=torch.ones(2, device="meta"),
            )
