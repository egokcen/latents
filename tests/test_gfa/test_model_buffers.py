"""Test Group Factor Analysis model buffer storage."""

from dataclasses import replace

import pytest
import torch

from latents.data import GroupLayout
from latents.gfa._model import GFAModel
from latents.gfa.fitting.initialization import initialize_gfa_variational_state
from latents.observation.gaussian import (
    BayesianGaussianObservationPosterior,
    BayesianGaussianObservationPrior,
    GaussianLoadingPosterior,
)


def _make_prior(dtype: torch.dtype = torch.float64) -> BayesianGaussianObservationPrior:
    """Construct a fixed prior for model buffer tests."""
    return BayesianGaussianObservationPrior.homogeneous(
        group_layout=GroupLayout((2, 1)),
        latent_dim=2,
        ard_shape=1.5,
        ard_rate=2.0,
        offset_precision=3.0,
        noise_precision_shape=2.5,
        noise_precision_rate=1.0,
        dtype=dtype,
    )


def _make_observation_posterior(
    prior: BayesianGaussianObservationPrior,
) -> BayesianGaussianObservationPosterior:
    """Construct a compatible posterior through GFA initialization."""
    observations = torch.tensor(
        [[1.0, -0.5, 0.2], [0.3, 0.8, -0.4], [-0.2, 0.4, 1.1]],
        dtype=prior.ard_shape.dtype,
        device=prior.ard_shape.device,
    )
    variational_state = initialize_gfa_variational_state(
        observations,
        prior,
        generator=torch.Generator(device=observations.device).manual_seed(17),
    )
    return variational_state.observation_posterior


def _prior_tensors(
    prior: BayesianGaussianObservationPrior,
) -> tuple[torch.Tensor, ...]:
    """Collect prior tensors for focused comparisons."""
    return (
        prior.ard_shape,
        prior.ard_rate,
        prior.offset_precision,
        prior.noise_precision_shape,
        prior.noise_precision_rate,
        prior.loading_mask,
    )


def _posterior_tensors(
    posterior: BayesianGaussianObservationPosterior,
) -> tuple[torch.Tensor, ...]:
    """Collect observation-posterior tensors for focused comparisons."""
    return (
        posterior.loading.mean,
        posterior.loading.covariance_factor,
        posterior.loading.loading_mask,
        posterior.ard.shape,
        posterior.ard.rate,
        posterior.offset.mean,
        posterior.offset.std,
        posterior.noise_precision.shape,
        posterior.noise_precision.rate,
    )


class TestGFAModel:
    """Tests for model buffer ownership."""

    def test_constructs_default_prior_from_group_dims(self) -> None:
        """The simple constructor creates the documented homogeneous prior."""
        model = GFAModel(group_layout=(2, 1), latent_dim=3)
        prior = model.prior

        assert model.group_layout == GroupLayout((2, 1))
        assert model.observation_dim == 3
        assert model.latent_dim == 3
        assert model.dtype == torch.float64
        assert model.device == torch.device("cpu")
        assert prior.ard_shape.shape == (2, 3)
        assert prior.offset_precision.shape == (3,)
        for tensor in _prior_tensors(prior)[:-1]:
            torch.testing.assert_close(tensor, torch.full_like(tensor, 1e-12))
        assert prior.loading_mask.all()
        assert not model.is_fitted
        assert not dict(model.named_parameters())

    def test_accepts_group_layout_and_tensor_options(self) -> None:
        """The simple constructor preserves layout metadata and tensor options."""
        group_layout = GroupLayout((2, 1), names=("first", "second"))

        model = GFAModel(
            group_layout=group_layout,
            latent_dim=2,
            dtype=torch.float32,
            device="cpu",
        )

        assert model.group_layout == group_layout
        assert model.dtype == torch.float32
        assert model.device == torch.device("cpu")

    def test_owns_independent_prior_buffers(self) -> None:
        """Alternate construction copies prior tensors into persistent buffers."""
        prior = _make_prior()
        model = GFAModel.from_prior(prior)
        model_prior = model.prior

        for original, stored in zip(
            _prior_tensors(prior), _prior_tensors(model_prior), strict=True
        ):
            assert original.data_ptr() != stored.data_ptr()
            torch.testing.assert_close(stored, original)
        assert dict(model.named_buffers())
        assert not dict(model.named_parameters())

    def test_reconstructs_prior_without_copying_buffers(self) -> None:
        """Repeated prior access wraps the same registered tensor storage."""
        model = GFAModel.from_prior(_make_prior())

        first = model.prior
        second = model.prior

        assert first is not second
        for first_tensor, second_tensor in zip(
            _prior_tensors(first), _prior_tensors(second), strict=True
        ):
            assert first_tensor is second_tensor

    def test_exposes_prior_structure(self) -> None:
        """Model metadata follows its fixed prior."""
        prior = _make_prior()
        model = GFAModel.from_prior(prior)

        assert model.group_layout == prior.group_layout
        assert model.observation_dim == 3
        assert model.latent_dim == 2
        assert model.dtype == torch.float64
        assert model.device == torch.device("cpu")
        assert not model.is_fitted

    def test_rejects_posterior_access_before_fit(self) -> None:
        """An unfitted model does not expose placeholder posterior values."""
        model = GFAModel.from_prior(_make_prior())

        with pytest.raises(RuntimeError, match="must be fitted"):
            _ = model.observation_posterior

    def test_stores_independent_detached_posterior_buffers(self) -> None:
        """Storing a fit copies its observation posterior without a graph."""
        prior = _make_prior()
        posterior = _make_observation_posterior(prior)
        loading = GaussianLoadingPosterior(
            group_layout=posterior.group_layout,
            mean=posterior.loading.mean.detach().clone().requires_grad_(),
            covariance_factor=posterior.loading.covariance_factor,
            loading_mask=posterior.loading.loading_mask,
        )
        posterior = replace(posterior, loading=loading)
        model = GFAModel.from_prior(prior)

        model._set_observation_posterior(posterior)
        stored = model.observation_posterior

        assert model.is_fitted
        for original, stored_tensor in zip(
            _posterior_tensors(posterior), _posterior_tensors(stored), strict=True
        ):
            assert original.data_ptr() != stored_tensor.data_ptr()
            torch.testing.assert_close(stored_tensor, original)
            assert not stored_tensor.requires_grad
            assert stored_tensor.grad_fn is None
        assert not dict(model.named_parameters())

    def test_to_converts_prior_and_fitted_floating_buffers(self) -> None:
        """Module conversion keeps prior and posterior buffers aligned."""
        prior = _make_prior()
        model = GFAModel.from_prior(prior)
        model._set_observation_posterior(_make_observation_posterior(prior))

        model.to(dtype=torch.float32)

        assert model.dtype == torch.float32
        for tensor in _prior_tensors(model.prior):
            expected_dtype = torch.bool if tensor.dtype == torch.bool else torch.float32
            assert tensor.dtype == expected_dtype
        for tensor in _posterior_tensors(model.observation_posterior):
            expected_dtype = torch.bool if tensor.dtype == torch.bool else torch.float32
            assert tensor.dtype == expected_dtype


class TestGFAModelValidation:
    """Tests for model buffer compatibility checks."""

    def test_rejects_invalid_prior_type(self) -> None:
        """Alternate construction requires a typed observation prior."""
        with pytest.raises(TypeError, match="prior"):
            GFAModel.from_prior(object())  # type: ignore[arg-type]

    def test_rejects_invalid_group_layout_type(self) -> None:
        """The simple constructor requires explicit group dimensions."""
        with pytest.raises(TypeError, match="group_layout"):
            GFAModel(group_layout=[2, 1], latent_dim=2)  # type: ignore[arg-type]

    def test_rejects_nonpositive_latent_dim(self) -> None:
        """The simple constructor requires a positive latent dimension."""
        with pytest.raises(ValueError, match="latent_dim"):
            GFAModel(group_layout=(2, 1), latent_dim=0)

    def test_rejects_nonfloating_dtype(self) -> None:
        """The simple constructor requires a floating-point dtype."""
        with pytest.raises(TypeError, match="dtype"):
            GFAModel(group_layout=(2, 1), latent_dim=2, dtype=torch.int64)

    @pytest.mark.parametrize(
        "mismatch", ["group_layout", "latent_dim", "dtype", "device"]
    )
    def test_rejects_incompatible_posterior(self, mismatch: str) -> None:
        """A fitted posterior must match all fixed model structure."""
        prior = _make_prior()
        posterior = _make_observation_posterior(prior)
        if mismatch == "group_layout":
            loading = replace(posterior.loading, group_layout=GroupLayout((1, 2)))
            posterior = replace(posterior, loading=loading)
        elif mismatch == "latent_dim":
            posterior = _make_observation_posterior(
                BayesianGaussianObservationPrior.homogeneous(
                    GroupLayout((2, 1)),
                    3,
                    ard_shape=1.5,
                    ard_rate=2.0,
                    offset_precision=3.0,
                    noise_precision_shape=2.5,
                    noise_precision_rate=1.0,
                )
            )
        elif mismatch == "dtype":
            posterior = _make_observation_posterior(_make_prior(torch.float32))
        else:
            loading = replace(
                posterior.loading,
                mean=posterior.loading.mean.to("meta"),
                covariance_factor=posterior.loading.covariance_factor.to("meta"),
                loading_mask=posterior.loading.loading_mask.to("meta"),
            )
            posterior = replace(
                posterior,
                loading=loading,
                ard=replace(
                    posterior.ard,
                    shape=posterior.ard.shape.to("meta"),
                    rate=posterior.ard.rate.to("meta"),
                ),
                offset=replace(
                    posterior.offset,
                    mean=posterior.offset.mean.to("meta"),
                    std=posterior.offset.std.to("meta"),
                ),
                noise_precision=replace(
                    posterior.noise_precision,
                    shape=posterior.noise_precision.shape.to("meta"),
                    rate=posterior.noise_precision.rate.to("meta"),
                ),
            )
        match = {
            "group_layout": "group layouts",
            "latent_dim": "latent dimensions",
            "dtype": "dtypes",
            "device": "same device",
        }[mismatch]

        with pytest.raises(ValueError, match=match):
            GFAModel.from_prior(prior)._set_observation_posterior(posterior)

    def test_rejects_incompatible_mask_without_replacing_posterior(self) -> None:
        """A failed update preserves an existing fitted posterior."""
        prior = _make_prior()
        posterior = _make_observation_posterior(prior)
        model = GFAModel.from_prior(prior)
        model._set_observation_posterior(posterior)
        existing_loading_mean = model.observation_posterior.loading.mean.clone()
        incompatible_loading = replace(
            posterior.loading,
            loading_mask=torch.zeros_like(posterior.loading.loading_mask),
        )
        incompatible_posterior = replace(posterior, loading=incompatible_loading)

        with pytest.raises(ValueError, match="loading masks"):
            model._set_observation_posterior(incompatible_posterior)

        torch.testing.assert_close(
            model.observation_posterior.loading.mean, existing_loading_mean
        )
