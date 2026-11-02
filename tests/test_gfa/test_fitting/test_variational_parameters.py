"""Test the internal GFA variational-parameter representation."""

import pytest
import torch

from latents.data import GroupLayout
from latents.distributions import DiagonalGaussianPosterior, GammaPosterior
from latents.gfa.fitting._variational_parameters import (
    GFAVariationalParameters,
    extract_variational_parameters,
    reconstruct_variational_state,
)
from latents.gfa.fitting.variational import GFAVariationalState
from latents.observation.gaussian import (
    BayesianGaussianObservationPosterior,
    GaussianLoadingPosterior,
)
from latents.state import StaticLatentPosterior


def _make_variational_state(
    *,
    dtype: torch.dtype = torch.float64,
    loading_mask: torch.Tensor | None = None,
    requires_grad: bool = False,
) -> tuple[GFAVariationalState, tuple[torch.Tensor, ...]]:
    """Construct a state and retain its leaf tensors for gradient checks."""
    group_layout = GroupLayout((2, 1))
    if loading_mask is None:
        loading_mask = torch.ones(2, 2, dtype=torch.bool)

    loading_mean = torch.tensor(
        [[0.8, -0.2], [0.1, 0.5], [0.6, 0.3]],
        dtype=dtype,
        requires_grad=requires_grad,
    )
    loading_covariance_factor = torch.tensor(
        [
            [[0.3, 0.0], [0.1, 0.2]],
            [[0.2, 0.0], [0.0, 0.4]],
            [[0.5, 0.0], [0.1, 0.3]],
        ],
        dtype=dtype,
        requires_grad=requires_grad,
    )
    ard_shape = torch.full((2, 2), 2.0, dtype=dtype, requires_grad=requires_grad)
    ard_rate = torch.full((2, 2), 1.5, dtype=dtype, requires_grad=requires_grad)
    offset_mean = torch.tensor(
        [0.2, -0.1, 0.3], dtype=dtype, requires_grad=requires_grad
    )
    offset_std = torch.full((3,), 0.4, dtype=dtype, requires_grad=requires_grad)
    noise_precision_shape = torch.full(
        (3,), 3.0, dtype=dtype, requires_grad=requires_grad
    )
    noise_precision_rate = torch.full(
        (3,), 2.0, dtype=dtype, requires_grad=requires_grad
    )
    latent_mean = torch.tensor(
        [[0.5, -0.4], [0.2, 0.7], [-0.3, 0.1], [0.8, 0.2]],
        dtype=dtype,
        requires_grad=requires_grad,
    )
    latent_covariance_cholesky = torch.tensor(
        [[0.6, 0.0], [0.1, 0.5]],
        dtype=dtype,
        requires_grad=requires_grad,
    )
    leaf_tensors = (
        loading_mean,
        loading_covariance_factor,
        ard_shape,
        ard_rate,
        offset_mean,
        offset_std,
        noise_precision_shape,
        noise_precision_rate,
        latent_mean,
        latent_covariance_cholesky,
    )

    observation_posterior = BayesianGaussianObservationPosterior(
        loading=GaussianLoadingPosterior(
            group_layout=group_layout,
            mean=loading_mean,
            covariance_factor=loading_covariance_factor,
            loading_mask=loading_mask,
        ),
        ard=GammaPosterior(shape=ard_shape, rate=ard_rate),
        offset=DiagonalGaussianPosterior(mean=offset_mean, std=offset_std),
        noise_precision=GammaPosterior(
            shape=noise_precision_shape,
            rate=noise_precision_rate,
        ),
    )
    variational_state = GFAVariationalState(
        observation_posterior=observation_posterior,
        latent_posterior=StaticLatentPosterior(
            mean=latent_mean,
            covariance_cholesky=latent_covariance_cholesky,
        ),
    )
    return variational_state, leaf_tensors


def _variational_state_tensors(
    variational_state: GFAVariationalState,
) -> tuple[torch.Tensor, ...]:
    """Collect typed-state tensors in variational-parameter field order."""
    observation_posterior = variational_state.observation_posterior
    return (
        observation_posterior.loading.mean,
        observation_posterior.loading.covariance_factor,
        observation_posterior.ard.shape,
        observation_posterior.ard.rate,
        observation_posterior.offset.mean,
        observation_posterior.offset.std,
        observation_posterior.noise_precision.shape,
        observation_posterior.noise_precision.rate,
        variational_state.latent_posterior.mean,
        variational_state.latent_posterior.covariance_cholesky,
    )


class TestVariationalParameterConversion:
    """Tests for conversion between typed and numerical representations."""

    def test_extraction_reuses_state_tensors(self) -> None:
        """Extraction neither clones nor detaches posterior parameters."""
        variational_state, _ = _make_variational_state()

        parameters = extract_variational_parameters(variational_state)

        assert isinstance(parameters, GFAVariationalParameters)
        for parameter, state_tensor in zip(
            parameters,
            _variational_state_tensors(variational_state),
            strict=True,
        ):
            assert parameter is state_tensor

    @pytest.mark.parametrize(
        "loading_mask",
        [
            torch.ones(2, 2, dtype=torch.bool),
            torch.tensor([[True, False], [True, True]]),
        ],
        ids=["all-active", "structurally-constrained"],
    )
    @pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
    def test_round_trip_preserves_values_and_metadata(
        self,
        loading_mask: torch.Tensor,
        dtype: torch.dtype,
    ) -> None:
        """Both loading topologies survive typed-to-numerical conversion."""
        variational_state, _ = _make_variational_state(
            dtype=dtype,
            loading_mask=loading_mask,
        )

        reconstructed = reconstruct_variational_state(
            extract_variational_parameters(variational_state),
            group_layout=variational_state.group_layout,
            loading_mask=loading_mask,
        )

        assert reconstructed.group_layout == variational_state.group_layout
        assert reconstructed.dtype == dtype
        assert reconstructed.device == variational_state.device
        assert torch.equal(
            reconstructed.observation_posterior.loading.loading_mask,
            loading_mask,
        )
        for actual, expected in zip(
            _variational_state_tensors(reconstructed),
            _variational_state_tensors(variational_state),
            strict=True,
        ):
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    def test_reconstruction_preserves_gradient_connectivity(self) -> None:
        """Typed reconstruction remains connected to every numerical parameter."""
        variational_state, leaf_tensors = _make_variational_state(requires_grad=True)
        reconstructed = reconstruct_variational_state(
            extract_variational_parameters(variational_state),
            group_layout=variational_state.group_layout,
            loading_mask=variational_state.observation_posterior.loading.loading_mask,
        )

        loss = sum(tensor.sum() for tensor in _variational_state_tensors(reconstructed))
        loss.backward()

        for tensor in leaf_tensors:
            assert tensor.grad is not None
