"""Test shared tensor functions for group factor analysis variational updates."""

from typing import NamedTuple

import pytest
import torch

from latents.gfa.fitting._variational_parameters import GFAVariationalParameters
from latents.gfa.fitting._variational_updates import (
    apply_private_variance_bound,
    cavi_parameter_step,
    expected_reconstruction_error,
    infer_latent_parameters,
    update_ard_parameters,
    update_loading_parameters,
    update_noise_precision_parameters,
)


class _LoadingUpdateInputs(NamedTuple):
    """Inputs shared by direct loading-update tests."""

    observations: torch.Tensor
    latent_mean: torch.Tensor
    latent_covariance_cholesky: torch.Tensor
    expected_ard: torch.Tensor
    offset_mean: torch.Tensor
    expected_noise_precision: torch.Tensor
    group_dims: tuple[int, ...]


class _NoisePrecisionUpdateInputs(NamedTuple):
    """Inputs shared by direct noise-precision-update tests."""

    observations: torch.Tensor
    loading_mean: torch.Tensor
    loading_covariance_factor: torch.Tensor
    offset_mean: torch.Tensor
    offset_std: torch.Tensor
    latent_mean: torch.Tensor
    latent_covariance_cholesky: torch.Tensor
    prior_shape: torch.Tensor
    prior_rate: torch.Tensor


class _CAVIStepInputs(NamedTuple):
    """Inputs shared by complete CAVI parameter-step tests."""

    observations: torch.Tensor
    parameters: GFAVariationalParameters
    prior_ard_shape: torch.Tensor
    prior_ard_rate: torch.Tensor
    prior_offset_precision: torch.Tensor
    prior_noise_precision_shape: torch.Tensor
    prior_noise_precision_rate: torch.Tensor
    group_dims: tuple[int, ...]


def _loading_update_inputs() -> _LoadingUpdateInputs:
    """Construct nontrivial tensors for direct loading-update tests."""
    observations = torch.tensor(
        [
            [1.0, -0.5, 0.2],
            [0.3, 0.8, -0.4],
            [-0.2, 0.4, 1.1],
            [0.6, -0.1, 0.5],
        ],
        dtype=torch.float64,
    )
    latent_mean = torch.tensor(
        [[0.5, -0.2], [1.0, 0.3], [-0.4, 0.8], [0.2, 0.6]],
        dtype=torch.float64,
    )
    latent_covariance_cholesky = torch.tensor(
        [[0.4, 0.0], [0.1, 0.3]],
        dtype=torch.float64,
    )
    expected_ard = torch.tensor(
        [[1.5, 2.0], [0.8, 1.2]],
        dtype=torch.float64,
    )
    offset_mean = torch.tensor([0.2, -0.1, 0.3], dtype=torch.float64)
    expected_noise_precision = torch.tensor(
        [2.0, 1.5, 3.0],
        dtype=torch.float64,
    )
    return _LoadingUpdateInputs(
        observations=observations,
        latent_mean=latent_mean,
        latent_covariance_cholesky=latent_covariance_cholesky,
        expected_ard=expected_ard,
        offset_mean=offset_mean,
        expected_noise_precision=expected_noise_precision,
        group_dims=(2, 1),
    )


def _noise_precision_update_inputs() -> _NoisePrecisionUpdateInputs:
    """Construct nontrivial tensors for direct noise-precision tests."""
    loading_inputs = _loading_update_inputs()
    loading_mean, loading_covariance_factor = update_loading_parameters(
        *loading_inputs,
        None,
    )
    return _NoisePrecisionUpdateInputs(
        observations=loading_inputs.observations,
        loading_mean=loading_mean,
        loading_covariance_factor=loading_covariance_factor,
        offset_mean=loading_inputs.offset_mean,
        offset_std=torch.tensor([0.2, 0.3, 0.4], dtype=torch.float64),
        latent_mean=loading_inputs.latent_mean,
        latent_covariance_cholesky=loading_inputs.latent_covariance_cholesky,
        prior_shape=torch.tensor([1.2, 1.5, 0.9], dtype=torch.float64),
        prior_rate=torch.tensor([0.7, 1.1, 0.8], dtype=torch.float64),
    )


def _cavi_step_inputs() -> _CAVIStepInputs:
    """Construct nontrivial variational and prior parameters for one step."""
    loading_inputs = _loading_update_inputs()
    return _CAVIStepInputs(
        observations=loading_inputs.observations,
        parameters=GFAVariationalParameters(
            loading_mean=torch.tensor(
                [[0.4, -0.1], [0.2, 0.5], [-0.3, 0.6]],
                dtype=torch.float64,
            ),
            loading_covariance_factor=torch.tensor(
                [
                    [[0.3, 0.0], [0.1, 0.2]],
                    [[0.2, 0.0], [-0.1, 0.4]],
                    [[0.4, 0.0], [0.2, 0.3]],
                ],
                dtype=torch.float64,
            ),
            ard_shape=torch.tensor(
                [[3.0, 4.0], [1.6, 2.4]],
                dtype=torch.float64,
            ),
            ard_rate=torch.full((2, 2), 2.0, dtype=torch.float64),
            offset_mean=loading_inputs.offset_mean,
            offset_std=torch.tensor([0.2, 0.3, 0.4], dtype=torch.float64),
            noise_precision_shape=torch.tensor(
                [4.0, 3.0, 6.0],
                dtype=torch.float64,
            ),
            noise_precision_rate=torch.full((3,), 2.0, dtype=torch.float64),
            latent_mean=loading_inputs.latent_mean,
            latent_covariance_cholesky=(loading_inputs.latent_covariance_cholesky),
        ),
        prior_ard_shape=torch.tensor(
            [[1.2, 1.5], [0.8, 1.1]],
            dtype=torch.float64,
        ),
        prior_ard_rate=torch.tensor(
            [[0.7, 0.9], [1.3, 0.6]],
            dtype=torch.float64,
        ),
        prior_offset_precision=torch.tensor(
            [0.8, 1.2, 1.0],
            dtype=torch.float64,
        ),
        prior_noise_precision_shape=torch.tensor(
            [1.2, 1.5, 0.9],
            dtype=torch.float64,
        ),
        prior_noise_precision_rate=torch.tensor(
            [0.7, 1.1, 0.8],
            dtype=torch.float64,
        ),
        group_dims=(2, 1),
    )


class TestCAVIParameterStep:
    """Tests for one complete tensor-only CAVI iteration."""

    def test_all_active_path_matches_explicit_mask(self) -> None:
        """Skipping structural masks preserves a fully active iteration."""
        inputs = _cavi_step_inputs()

        fast = cavi_parameter_step(
            inputs.observations,
            inputs.parameters,
            prior_ard_shape=inputs.prior_ard_shape,
            prior_ard_rate=inputs.prior_ard_rate,
            prior_offset_precision=inputs.prior_offset_precision,
            prior_noise_precision_shape=inputs.prior_noise_precision_shape,
            prior_noise_precision_rate=inputs.prior_noise_precision_rate,
            group_dims=inputs.group_dims,
            loading_mask=None,
            minimum_private_variance=None,
        )
        masked = cavi_parameter_step(
            inputs.observations,
            inputs.parameters,
            prior_ard_shape=inputs.prior_ard_shape,
            prior_ard_rate=inputs.prior_ard_rate,
            prior_offset_precision=inputs.prior_offset_precision,
            prior_noise_precision_shape=inputs.prior_noise_precision_shape,
            prior_noise_precision_rate=inputs.prior_noise_precision_rate,
            group_dims=inputs.group_dims,
            loading_mask=torch.ones(2, 2, dtype=torch.bool),
            minimum_private_variance=None,
        )

        for fast_tensor, masked_tensor in zip(fast, masked, strict=True):
            torch.testing.assert_close(fast_tensor, masked_tensor, rtol=0, atol=0)
        assert fast.loading_covariance_factor.is_contiguous()
        assert fast.latent_covariance_cholesky.is_contiguous()

    def test_private_variance_bound_precedes_latent_inference(self) -> None:
        """Latent inference consumes the bounded noise-precision parameters."""
        inputs = _cavi_step_inputs()
        unbounded = cavi_parameter_step(
            inputs.observations,
            inputs.parameters,
            prior_ard_shape=inputs.prior_ard_shape,
            prior_ard_rate=inputs.prior_ard_rate,
            prior_offset_precision=inputs.prior_offset_precision,
            prior_noise_precision_shape=inputs.prior_noise_precision_shape,
            prior_noise_precision_rate=inputs.prior_noise_precision_rate,
            group_dims=inputs.group_dims,
            loading_mask=None,
            minimum_private_variance=None,
        )
        # Doubling the unconstrained private variance activates the bound in
        # every observed dimension.
        minimum_private_variance = (
            2 * unbounded.noise_precision_rate / unbounded.noise_precision_shape
        )

        bounded = cavi_parameter_step(
            inputs.observations,
            inputs.parameters,
            prior_ard_shape=inputs.prior_ard_shape,
            prior_ard_rate=inputs.prior_ard_rate,
            prior_offset_precision=inputs.prior_offset_precision,
            prior_noise_precision_shape=inputs.prior_noise_precision_shape,
            prior_noise_precision_rate=inputs.prior_noise_precision_rate,
            group_dims=inputs.group_dims,
            loading_mask=None,
            minimum_private_variance=minimum_private_variance,
        )
        expected_latent_mean, expected_latent_factor = infer_latent_parameters(
            inputs.observations,
            bounded.loading_mean,
            bounded.loading_covariance_factor,
            bounded.offset_mean,
            bounded.noise_precision_shape / bounded.noise_precision_rate,
        )

        torch.testing.assert_close(
            bounded.noise_precision_rate,
            bounded.noise_precision_shape * minimum_private_variance,
        )
        torch.testing.assert_close(bounded.latent_mean, expected_latent_mean)
        torch.testing.assert_close(
            bounded.latent_covariance_cholesky,
            expected_latent_factor,
        )


class TestUpdateLoadingParameters:
    """Tests for the loading-parameter tensor function."""

    def test_all_active_path_matches_explicit_mask(self) -> None:
        """Skipping masks preserves the fully active numerical update."""
        inputs = _loading_update_inputs()

        fast_mean, fast_factor = update_loading_parameters(*inputs, None)
        masked_mean, masked_factor = update_loading_parameters(
            *inputs,
            torch.ones(2, 2, dtype=torch.bool),
        )

        torch.testing.assert_close(fast_mean, masked_mean, rtol=0, atol=0)
        torch.testing.assert_close(fast_factor, masked_factor, rtol=0, atol=0)
        assert fast_factor.is_contiguous()
        assert masked_factor.is_contiguous()

    def test_structural_mask_returns_exact_zeros(self) -> None:
        """The numerical result restores zeros before typed reconstruction."""
        loading_mask = torch.tensor([[True, False], [False, True]])
        mean, covariance_factor = update_loading_parameters(
            *_loading_update_inputs(),
            loading_mask,
        )

        # The first two observation rows belong to group 0; the final row
        # belongs to group 1.
        observation_loading_mask = torch.tensor(
            [[True, False], [True, False], [False, True]]
        )
        factor_mask = observation_loading_mask.unsqueeze(
            -1
        ) & observation_loading_mask.unsqueeze(-2)

        assert torch.equal(
            mean[~observation_loading_mask],
            torch.zeros_like(mean[~observation_loading_mask]),
        )
        assert torch.equal(
            covariance_factor[~factor_mask],
            torch.zeros_like(covariance_factor[~factor_mask]),
        )
        assert covariance_factor.is_contiguous()


class TestUpdateARDParameters:
    """Tests for the automatic relevance determination tensor function."""

    def test_all_active_path_matches_explicit_mask(self) -> None:
        """The all-active path matches an explicit all-true loading mask."""
        loading_mean, loading_covariance_factor = update_loading_parameters(
            *_loading_update_inputs(),
            None,
        )
        prior_shape = torch.tensor(
            [[1.2, 1.5], [0.8, 1.1]],
            dtype=torch.float64,
        )
        prior_rate = torch.tensor(
            [[0.7, 0.9], [1.3, 0.6]],
            dtype=torch.float64,
        )
        fast_shape, fast_rate = update_ard_parameters(
            loading_mean=loading_mean,
            loading_covariance_factor=loading_covariance_factor,
            prior_shape=prior_shape,
            prior_rate=prior_rate,
            group_dims=(2, 1),
            loading_mask=None,
        )
        masked_shape, masked_rate = update_ard_parameters(
            loading_mean=loading_mean,
            loading_covariance_factor=loading_covariance_factor,
            prior_shape=prior_shape,
            prior_rate=prior_rate,
            group_dims=(2, 1),
            loading_mask=torch.ones(2, 2, dtype=torch.bool),
        )

        torch.testing.assert_close(fast_shape, masked_shape, rtol=0, atol=0)
        torch.testing.assert_close(fast_rate, masked_rate, rtol=0, atol=0)


class TestInferLatentParameters:
    """Tests for the latent-parameter tensor function."""

    def test_matches_direct_precision_inversion(self) -> None:
        """Posterior statistics agree with an independent covariance form."""
        inputs = _loading_update_inputs()
        loading_mean, loading_covariance_factor = update_loading_parameters(
            *inputs,
            None,
        )
        loading_covariance = loading_covariance_factor @ loading_covariance_factor.mT
        loading_second_moment = (
            loading_mean.unsqueeze(-1) * loading_mean.unsqueeze(-2) + loading_covariance
        )
        expected_precision = torch.eye(2, dtype=torch.float64) + torch.einsum(
            "d,dij->ij",
            inputs.expected_noise_precision,
            loading_second_moment,
        )
        expected_covariance = torch.linalg.inv(expected_precision)
        expected_mean = (
            (
                (inputs.observations - inputs.offset_mean)
                * inputs.expected_noise_precision
            )
            @ loading_mean
            @ expected_covariance
        )

        mean, covariance_cholesky = infer_latent_parameters(
            inputs.observations,
            loading_mean,
            loading_covariance_factor,
            inputs.offset_mean,
            inputs.expected_noise_precision,
        )

        torch.testing.assert_close(mean, expected_mean)
        torch.testing.assert_close(
            covariance_cholesky @ covariance_cholesky.mT,
            expected_covariance,
        )
        assert covariance_cholesky.is_contiguous()


class TestExpectedReconstructionError:
    """Tests for expected reconstruction error from posterior tensors."""

    def test_matches_explicit_covariance_calculation(self) -> None:
        """The factor form matches a calculation using full covariances."""
        inputs = _noise_precision_update_inputs()
        latent_covariance = (
            inputs.latent_covariance_cholesky @ inputs.latent_covariance_cholesky.mT
        )
        loading_covariance = (
            inputs.loading_covariance_factor @ inputs.loading_covariance_factor.mT
        )
        loading_second_moment = (
            inputs.loading_mean.unsqueeze(-1) * inputs.loading_mean.unsqueeze(-2)
            + loading_covariance
        )
        mean_residual = (
            inputs.observations
            - inputs.offset_mean
            - inputs.latent_mean @ inputs.loading_mean.mT
        )

        offset_uncertainty = inputs.observations.shape[0] * inputs.offset_std.square()
        latent_uncertainty = inputs.observations.shape[0] * torch.einsum(
            "dij,ij->d",
            loading_second_moment,
            latent_covariance,
        )
        latent_mean_outer_sum = inputs.latent_mean.mT @ inputs.latent_mean
        loading_uncertainty = torch.einsum(
            "dij,ij->d",
            loading_covariance,
            latent_mean_outer_sum,
        )
        expected = (
            mean_residual.square().sum(dim=0)
            + offset_uncertainty
            + latent_uncertainty
            + loading_uncertainty
        )

        actual = expected_reconstruction_error(*inputs[:7])

        torch.testing.assert_close(actual, expected)


class TestUpdateNoisePrecisionParameters:
    """Tests for the noise-precision-parameter tensor function."""

    def test_matches_conjugate_update(self) -> None:
        """Shape and rate add the expected sample and residual terms."""
        inputs = _noise_precision_update_inputs()
        reconstruction_error = expected_reconstruction_error(*inputs[:7])

        shape, rate = update_noise_precision_parameters(*inputs)

        torch.testing.assert_close(
            shape,
            inputs.prior_shape + 0.5 * inputs.observations.shape[0],
        )
        torch.testing.assert_close(
            rate,
            inputs.prior_rate + 0.5 * reconstruction_error,
        )


class TestApplyPrivateVarianceBound:
    """Tests for the private-variance-bound tensor function."""

    def test_matches_expected_precision_cap(self) -> None:
        """Adjusted rates reproduce elementwise expected-precision capping."""
        shape = torch.tensor([2.0, 3.0, 4.0], dtype=torch.float64)
        rate = torch.tensor([4.0, 3.0, 1.0], dtype=torch.float64)
        minimum_private_variance = torch.tensor(
            [1.0, 1.5, 0.5],
            dtype=torch.float64,
        )

        bounded_rate = apply_private_variance_bound(
            shape,
            rate,
            minimum_private_variance,
        )

        expected_mean_precision = torch.minimum(
            shape / rate,
            minimum_private_variance.reciprocal(),
        )
        torch.testing.assert_close(shape / bounded_rate, expected_mean_precision)
        torch.testing.assert_close(
            bounded_rate,
            torch.tensor([4.0, 4.5, 2.0], dtype=torch.float64),
        )

    def test_gradients_follow_selected_branches(self) -> None:
        """Each output branch sends gradients only through its selected inputs."""
        shape = torch.tensor(
            [2.0, 3.0, 4.0],
            dtype=torch.float64,
            requires_grad=True,
        )
        rate = torch.tensor(
            [4.0, 3.0, 1.0],
            dtype=torch.float64,
            requires_grad=True,
        )
        minimum_private_variance = torch.tensor(
            [1.0, 1.5, 0.5],
            dtype=torch.float64,
            requires_grad=True,
        )

        bounded_rate = apply_private_variance_bound(
            shape,
            rate,
            minimum_private_variance,
        )
        gradients = torch.autograd.grad(
            bounded_rate.sum(),
            (shape, rate, minimum_private_variance),
        )

        # The first entry is unconstrained and preserves its original rate.
        # The other entries use shape * minimum_private_variance.
        torch.testing.assert_close(
            gradients[0],
            torch.tensor([0.0, 1.5, 0.5], dtype=torch.float64),
        )
        torch.testing.assert_close(
            gradients[1],
            torch.tensor([1.0, 0.0, 0.0], dtype=torch.float64),
        )
        torch.testing.assert_close(
            gradients[2],
            torch.tensor([0.0, 3.0, 4.0], dtype=torch.float64),
        )

    def test_passes_autograd_gradcheck(self) -> None:
        """The piecewise update has correct derivatives away from its boundary."""
        inputs = (
            torch.tensor([2.0, 3.0, 4.0], dtype=torch.float64, requires_grad=True),
            torch.tensor([4.0, 3.0, 1.0], dtype=torch.float64, requires_grad=True),
            torch.tensor([1.0, 1.5, 0.5], dtype=torch.float64, requires_grad=True),
        )

        assert torch.autograd.gradcheck(apply_private_variance_bound, inputs)

    @pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
    def test_preserves_dtype_and_device(self, dtype: torch.dtype) -> None:
        """The bound preserves the shared input dtype and device."""
        bounded_rate = apply_private_variance_bound(
            torch.tensor([2.0, 3.0], dtype=dtype),
            torch.tensor([4.0, 1.0], dtype=dtype),
            torch.tensor([1.0, 0.5], dtype=dtype),
        )

        assert bounded_rate.dtype == dtype
        assert bounded_rate.device.type == "cpu"

    def test_does_not_mutate_inputs(self) -> None:
        """The bound leaves all source tensors unchanged."""
        shape = torch.tensor([2.0, 3.0], dtype=torch.float64)
        rate = torch.tensor([4.0, 1.0], dtype=torch.float64)
        minimum_private_variance = torch.tensor([1.0, 0.5], dtype=torch.float64)
        originals = tuple(
            tensor.clone() for tensor in (shape, rate, minimum_private_variance)
        )

        apply_private_variance_bound(shape, rate, minimum_private_variance)

        for tensor, original in zip(
            (shape, rate, minimum_private_variance),
            originals,
            strict=True,
        ):
            torch.testing.assert_close(tensor, original)
