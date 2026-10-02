"""Test concrete Gaussian observation parameters."""

import pytest
import torch

from latents.observation.gaussian import GaussianObservationParams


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
