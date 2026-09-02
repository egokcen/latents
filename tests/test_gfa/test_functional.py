"""Test pure Group Factor Analysis inference updates."""

import pytest
import torch

from latents.data import GroupLayout
from latents.distributions import DiagonalGaussianPosterior, GammaPosterior
from latents.gfa.functional import update_latent_posterior, update_loading_posterior
from latents.observation.gaussian import (
    BayesianGaussianObservationPosterior,
    GaussianLoadingPosterior,
)
from latents.state import StaticLatentPosterior


def _make_observation_posterior(
    *,
    dtype: torch.dtype = torch.float64,
    device: torch.device | str = "cpu",
    loading_mask: torch.Tensor | None = None,
) -> BayesianGaussianObservationPosterior:
    """Construct a nontrivial observation posterior for update tests."""
    layout = GroupLayout((3, 2))
    latent_dim = 2
    if loading_mask is None:
        loading_mask = torch.ones(
            layout.n_groups,
            latent_dim,
            dtype=torch.bool,
            device=device,
        )

    loading_mean = torch.tensor(
        [
            [0.8, -0.2],
            [0.1, 0.5],
            [-0.4, 0.3],
            [0.6, 0.2],
            [-0.1, 0.7],
        ],
        dtype=dtype,
        device=device,
    )
    covariance_factor = torch.tensor(
        [
            [[0.30, 0.00], [0.05, 0.25]],
            [[0.25, 0.00], [-0.02, 0.20]],
            [[0.20, 0.00], [0.04, 0.35]],
            [[0.15, 0.00], [0.01, 0.30]],
            [[0.28, 0.00], [-0.03, 0.22]],
        ],
        dtype=dtype,
        device=device,
    )
    return BayesianGaussianObservationPosterior(
        loading=GaussianLoadingPosterior(
            layout=layout,
            mean=loading_mean,
            # Gradient perturbations must remain within the posterior's
            # lower-triangular covariance-factor parameterization.
            covariance_factor=torch.tril(covariance_factor),
            loading_mask=loading_mask,
        ),
        ard=GammaPosterior(
            shape=torch.full(
                (layout.n_groups, latent_dim), 2.0, dtype=dtype, device=device
            ),
            rate=torch.ones(layout.n_groups, latent_dim, dtype=dtype, device=device),
        ),
        offset=DiagonalGaussianPosterior(
            mean=torch.tensor([0.2, -0.1, 0.3, 0.0, -0.2], dtype=dtype, device=device),
            std=torch.full((layout.dim,), 0.1, dtype=dtype, device=device),
        ),
        noise_precision=GammaPosterior(
            shape=torch.tensor([3.0, 4.0, 5.0, 6.0, 7.0], dtype=dtype, device=device),
            rate=torch.tensor([1.5, 2.5, 2.0, 3.0, 3.5], dtype=dtype, device=device),
        ),
    )


def _make_observations(
    *,
    dtype: torch.dtype = torch.float64,
    device: torch.device | str = "cpu",
) -> torch.Tensor:
    """Construct feature-last observations for update tests."""
    return torch.tensor(
        [
            [1.0, -0.5, 0.2, 0.7, -1.0],
            [0.3, 0.8, -0.4, 1.2, 0.1],
            [-0.2, 0.4, 1.1, -0.6, 0.5],
        ],
        dtype=dtype,
        device=device,
    )


def _make_latent_posterior(
    *,
    n_samples: int = 3,
    latent_dim: int = 2,
    dtype: torch.dtype = torch.float64,
    device: torch.device | str = "cpu",
) -> StaticLatentPosterior:
    """Construct a nontrivial static latent posterior for update tests."""
    if (n_samples, latent_dim) == (3, 2):
        mean = torch.tensor(
            [[0.5, -0.2], [1.0, 0.3], [-0.4, 0.8]],
            dtype=dtype,
            device=device,
        )
        covariance_cholesky = torch.tensor(
            [[0.4, 0.0], [0.1, 0.3]],
            dtype=dtype,
            device=device,
        )
    else:
        mean = torch.ones(n_samples, latent_dim, dtype=dtype, device=device)
        covariance_cholesky = torch.eye(latent_dim, dtype=dtype, device=device)
    return StaticLatentPosterior(
        mean=mean,
        covariance_cholesky=covariance_cholesky,
    )


def _latent_update_for_gradcheck(
    observations: torch.Tensor,
    loading_mean: torch.Tensor,
    covariance_factor: torch.Tensor,
    offset_mean: torch.Tensor,
    noise_shape: torch.Tensor,
    noise_rate: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Expose differentiable update inputs to PyTorch gradient checking."""
    layout = GroupLayout((3, 2))
    latent_dim = loading_mean.shape[1]
    observation_posterior = BayesianGaussianObservationPosterior(
        loading=GaussianLoadingPosterior(
            layout=layout,
            mean=loading_mean,
            covariance_factor=covariance_factor,
            loading_mask=torch.ones(
                layout.n_groups,
                latent_dim,
                dtype=torch.bool,
                device=loading_mean.device,
            ),
        ),
        ard=GammaPosterior(
            shape=torch.ones(
                layout.n_groups,
                latent_dim,
                dtype=loading_mean.dtype,
                device=loading_mean.device,
            ),
            rate=torch.ones(
                layout.n_groups,
                latent_dim,
                dtype=loading_mean.dtype,
                device=loading_mean.device,
            ),
        ),
        offset=DiagonalGaussianPosterior(
            mean=offset_mean,
            std=torch.ones_like(offset_mean),
        ),
        noise_precision=GammaPosterior(shape=noise_shape, rate=noise_rate),
    )
    posterior = update_latent_posterior(observations, observation_posterior)
    return posterior.mean, posterior.covariance_cholesky


def _loading_update_for_gradcheck(
    observations: torch.Tensor,
    latent_mean: torch.Tensor,
    latent_covariance_cholesky: torch.Tensor,
    ard_shape: torch.Tensor,
    ard_rate: torch.Tensor,
    offset_mean: torch.Tensor,
    noise_shape: torch.Tensor,
    noise_rate: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Expose differentiable loading-update inputs to gradient checking."""
    reference = _make_observation_posterior()
    observation_posterior = BayesianGaussianObservationPosterior(
        loading=reference.loading,
        ard=GammaPosterior(shape=ard_shape, rate=ard_rate),
        offset=DiagonalGaussianPosterior(
            mean=offset_mean,
            std=reference.offset.std,
        ),
        noise_precision=GammaPosterior(shape=noise_shape, rate=noise_rate),
    )
    latent_posterior = StaticLatentPosterior(
        mean=latent_mean,
        # Numerical perturbations must remain within the Cholesky
        # parameterization used by the latent posterior.
        covariance_cholesky=torch.tril(latent_covariance_cholesky),
    )
    posterior = update_loading_posterior(
        observations,
        observation_posterior,
        latent_posterior,
    )
    return posterior.mean, posterior.covariance_factor


class TestUpdateLatentPosterior:
    """Tests for the static latent coordinate update."""

    def test_matches_independent_linear_gaussian_calculation(self) -> None:
        """Posterior statistics agree with direct precision inversion."""
        observations = _make_observations()
        observation_posterior = _make_observation_posterior()
        loading = observation_posterior.loading
        noise_precision = observation_posterior.noise_precision.mean

        expected_precision = torch.eye(2, dtype=torch.float64) + torch.einsum(
            # noise precision: (observation_dim,), loading moments:
            # (observation_dim, latent_dim, latent_dim) -> (latent_dim, latent_dim)
            "d,dij->ij",
            noise_precision,
            loading.second_moment,
        )
        expected_covariance = torch.linalg.inv(expected_precision)
        expected_mean = (
            ((observations - observation_posterior.offset.mean) * noise_precision)
            @ loading.mean
            @ expected_covariance
        )

        posterior = update_latent_posterior(observations, observation_posterior)

        assert posterior.mean.shape == (3, 2)
        assert posterior.covariance_cholesky.shape == (2, 2)
        torch.testing.assert_close(posterior.mean, expected_mean)
        torch.testing.assert_close(posterior.covariance[0], expected_covariance)

    def test_structural_loading_mask_matches_explicit_zero_blocks(self) -> None:
        """Inactive loading blocks have exactly the zero-loading limiting effect."""
        observations = _make_observations()
        loading_mask = torch.tensor([[True, False], [True, True]])
        masked_posterior = _make_observation_posterior(loading_mask=loading_mask)

        observation_mask = masked_posterior.loading.observation_loading_mask
        # Apply the vector mask to both latent axes of each row covariance.
        # (observation_dim, latent_dim) ->
        # (observation_dim, latent_dim, latent_dim)
        factor_mask = observation_mask.unsqueeze(-1) & observation_mask.unsqueeze(-2)
        unmasked_reference = _make_observation_posterior()
        zero_loading_mean = torch.where(
            observation_mask,
            unmasked_reference.loading.mean,
            torch.zeros_like(unmasked_reference.loading.mean),
        )
        zero_covariance_factor = torch.where(
            factor_mask,
            unmasked_reference.loading.covariance_factor,
            torch.zeros_like(unmasked_reference.loading.covariance_factor),
        )
        zero_loading_second_moment = (
            zero_covariance_factor @ zero_covariance_factor.mT
            + zero_loading_mean.unsqueeze(-1) * zero_loading_mean.unsqueeze(-2)
        )
        noise_precision = unmasked_reference.noise_precision.mean
        expected_precision = torch.eye(2, dtype=torch.float64) + torch.einsum(
            "d,dij->ij",
            noise_precision,
            zero_loading_second_moment,
        )
        expected_covariance = torch.linalg.inv(expected_precision)
        expected_mean = (
            ((observations - unmasked_reference.offset.mean) * noise_precision)
            @ zero_loading_mean
            @ expected_covariance
        )

        actual = update_latent_posterior(observations, masked_posterior)

        torch.testing.assert_close(actual.mean, expected_mean)
        torch.testing.assert_close(actual.covariance[0], expected_covariance)

    @pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
    def test_preserves_dtype_and_device(self, dtype: torch.dtype) -> None:
        """The update preserves the observation dtype and device."""
        posterior = update_latent_posterior(
            _make_observations(dtype=dtype),
            _make_observation_posterior(dtype=dtype),
        )

        assert posterior.mean.dtype == dtype
        assert posterior.covariance_cholesky.dtype == dtype
        assert posterior.mean.device.type == "cpu"
        assert posterior.covariance_cholesky.device.type == "cpu"

    def test_passes_autograd_gradcheck(self) -> None:
        """Posterior statistics have correct local derivatives."""
        observations = _make_observations().requires_grad_()
        reference = _make_observation_posterior()
        loading_mean = reference.loading.mean.detach().requires_grad_()
        covariance_factor = (
            reference.loading.covariance_factor.detach().requires_grad_()
        )
        offset_mean = reference.offset.mean.detach().requires_grad_()
        noise_shape = reference.noise_precision.shape.detach().requires_grad_()
        noise_rate = reference.noise_precision.rate.detach().requires_grad_()

        assert torch.autograd.gradcheck(
            _latent_update_for_gradcheck,
            (
                observations,
                loading_mean,
                covariance_factor,
                offset_mean,
                noise_shape,
                noise_rate,
            ),
        )


class TestUpdateLatentPosteriorValidation:
    """Tests for latent-update input validation."""

    @pytest.mark.parametrize(
        "observations", [object(), torch.ones(2, 5, dtype=torch.int64)]
    )
    def test_rejects_invalid_observation_type(self, observations: object) -> None:
        """Observations must be a floating-point tensor."""
        with pytest.raises(TypeError, match="observations must be a"):
            update_latent_posterior(
                observations,  # type: ignore[arg-type]
                _make_observation_posterior(),
            )

    def test_rejects_invalid_posterior_type(self) -> None:
        """The parameter posterior must have the prescribed type."""
        with pytest.raises(TypeError, match="observation_posterior must be a"):
            update_latent_posterior(
                _make_observations(),
                object(),  # type: ignore[arg-type]
            )

    @pytest.mark.parametrize(
        ("observations", "match"),
        [
            (torch.ones(5), "must have shape"),
            (torch.ones(2, 3, 5), "must have shape"),
            (torch.ones(0, 5), "at least one sample"),
            (torch.ones(2, 4), "same observation_dim"),
        ],
    )
    def test_rejects_incompatible_observation_shape(
        self,
        observations: torch.Tensor,
        match: str,
    ) -> None:
        """Observations must follow the feature-last static shape contract."""
        with pytest.raises(ValueError, match=match):
            update_latent_posterior(
                observations.to(torch.float64),
                _make_observation_posterior(),
            )

    def test_rejects_mismatched_dtype(self) -> None:
        """Observations and parameter posterior must share one dtype."""
        with pytest.raises(ValueError, match="identical dtypes"):
            update_latent_posterior(
                _make_observations(dtype=torch.float32),
                _make_observation_posterior(dtype=torch.float64),
            )

    def test_rejects_mismatched_device(self) -> None:
        """Observations and parameter posterior must reside on one device."""
        with pytest.raises(ValueError, match="same device"):
            update_latent_posterior(
                _make_observations(device="meta"),
                _make_observation_posterior(),
            )


class TestUpdateLoadingPosterior:
    """Tests for the grouped loading coordinate update."""

    def test_matches_independent_fully_active_calculation(self) -> None:
        """Posterior statistics agree with batched direct inversion."""
        observations = _make_observations()
        observation_posterior = _make_observation_posterior()
        latent_posterior = _make_latent_posterior()
        noise_precision = observation_posterior.noise_precision.mean
        ard_mean = observation_posterior.ard.mean
        # Repeat the two group-level rows across their 3 and 2 observation rows.
        # (n_groups, latent_dim) -> (observation_dim, latent_dim)
        observation_ard_mean = torch.cat(
            (
                ard_mean[0].expand(3, -1),
                ard_mean[1].expand(2, -1),
            )
        )
        # noise precision: (observation_dim,) ->
        # (observation_dim, 1, 1) for the row-wise precision batch
        expected_precision = torch.diag_embed(observation_ard_mean) + (
            noise_precision[:, None, None] * latent_posterior.summed_second_moment
        )
        expected_covariance = torch.linalg.inv(expected_precision)
        # centered observations: (n_samples, observation_dim), latent mean:
        # (n_samples, latent_dim) -> (observation_dim, latent_dim)
        observation_latent_cross = (
            observations - observation_posterior.offset.mean
        ).mT @ latent_posterior.mean
        expected_mean = noise_precision[:, None] * torch.einsum(
            "dij,dj->di",
            expected_covariance,
            observation_latent_cross,
        )

        posterior = update_loading_posterior(
            observations,
            observation_posterior,
            latent_posterior,
        )

        assert posterior.mean.shape == (5, 2)
        assert posterior.covariance_factor.shape == (5, 2, 2)
        torch.testing.assert_close(posterior.mean, expected_mean)
        torch.testing.assert_close(posterior.covariance, expected_covariance)

    def test_mask_matches_reduced_active_subspace_updates(self) -> None:
        """Fixed-size masked solves equal explicit active-coordinate solves."""
        observations = _make_observations()
        loading_mask = torch.tensor([[True, False], [True, True]])
        observation_posterior = _make_observation_posterior(loading_mask=loading_mask)
        latent_posterior = _make_latent_posterior()
        posterior = update_loading_posterior(
            observations,
            observation_posterior,
            latent_posterior,
        )

        observation_mask = posterior.observation_loading_mask
        noise_precision = observation_posterior.noise_precision.mean
        observation_latent_cross = (
            observations - observation_posterior.offset.mean
        ).mT @ latent_posterior.mean
        expected_mean = torch.zeros_like(posterior.mean)
        expected_covariance = torch.zeros_like(posterior.covariance)

        # Solving each reduced active subspace independently provides a reference
        # distinct from the fixed-size masked system used in production.
        for observation_index in range(posterior.observation_dim):
            group_index = 0 if observation_index < 3 else 1
            active = observation_mask[observation_index]
            active_precision = torch.diag(
                observation_posterior.ard.mean[group_index, active]
            ) + (
                noise_precision[observation_index]
                * latent_posterior.summed_second_moment[active][:, active]
            )
            active_covariance = torch.linalg.inv(active_precision)
            active_mean = (
                noise_precision[observation_index]
                * active_covariance
                @ observation_latent_cross[observation_index, active]
            )
            expected_mean[observation_index, active] = active_mean
            # The Boolean outer product selects the active-by-active block in
            # the full covariance without assuming contiguous active indices.
            expected_covariance[observation_index][
                active[:, None] & active[None, :]
            ] = active_covariance.ravel()

        matrix_mask = observation_mask.unsqueeze(-1) & observation_mask.unsqueeze(-2)
        torch.testing.assert_close(posterior.mean, expected_mean)
        torch.testing.assert_close(posterior.covariance, expected_covariance)
        assert torch.count_nonzero(posterior.mean[~observation_mask]) == 0
        assert torch.count_nonzero(posterior.covariance[~matrix_mask]) == 0

    def test_inactive_ard_parameters_have_zero_gradients(self) -> None:
        """Masked loading statistics do not depend on inactive ARD inputs."""
        loading_mask = torch.tensor([[True, False], [True, True]])
        reference = _make_observation_posterior(loading_mask=loading_mask)
        ard_shape = torch.tensor(
            [[2.0, 3.0], [4.0, 5.0]],
            dtype=torch.float64,
            requires_grad=True,
        )
        ard_rate = torch.tensor(
            [[1.0, 1.5], [2.0, 2.5]],
            dtype=torch.float64,
            requires_grad=True,
        )
        observation_posterior = BayesianGaussianObservationPosterior(
            loading=reference.loading,
            ard=GammaPosterior(shape=ard_shape, rate=ard_rate),
            offset=reference.offset,
            noise_precision=reference.noise_precision,
        )

        posterior = update_loading_posterior(
            _make_observations(),
            observation_posterior,
            _make_latent_posterior(),
        )
        shape_gradient, rate_gradient = torch.autograd.grad(
            posterior.mean.sum() + posterior.covariance.sum(),
            (ard_shape, ard_rate),
        )

        assert torch.count_nonzero(shape_gradient[~loading_mask]) == 0
        assert torch.count_nonzero(rate_gradient[~loading_mask]) == 0
        assert torch.all(torch.isfinite(shape_gradient[loading_mask]))
        assert torch.all(torch.isfinite(rate_gradient[loading_mask]))
        assert torch.all(shape_gradient[loading_mask] != 0)
        assert torch.all(rate_gradient[loading_mask] != 0)

    @pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
    def test_preserves_dtype_and_device(self, dtype: torch.dtype) -> None:
        """The update preserves the shared input dtype and device."""
        posterior = update_loading_posterior(
            _make_observations(dtype=dtype),
            _make_observation_posterior(dtype=dtype),
            _make_latent_posterior(dtype=dtype),
        )

        assert posterior.mean.dtype == dtype
        assert posterior.covariance_factor.dtype == dtype
        assert posterior.mean.device.type == "cpu"
        assert posterior.covariance_factor.device.type == "cpu"

    def test_does_not_mutate_inputs(self) -> None:
        """The functional update leaves every source tensor unchanged."""
        observations = _make_observations()
        observation_posterior = _make_observation_posterior()
        latent_posterior = _make_latent_posterior()
        source_tensors = (
            observations,
            observation_posterior.loading.mean,
            observation_posterior.ard.shape,
            observation_posterior.offset.mean,
            observation_posterior.noise_precision.shape,
            latent_posterior.mean,
            latent_posterior.covariance_cholesky,
        )
        original_values = tuple(tensor.clone() for tensor in source_tensors)

        update_loading_posterior(
            observations,
            observation_posterior,
            latent_posterior,
        )

        for tensor, original in zip(source_tensors, original_values, strict=True):
            torch.testing.assert_close(tensor, original)

    def test_passes_autograd_gradcheck(self) -> None:
        """Loading posterior statistics have correct local derivatives."""
        observations = _make_observations().requires_grad_()
        latent_posterior = _make_latent_posterior()
        observation_posterior = _make_observation_posterior()
        inputs = (
            observations,
            latent_posterior.mean.detach().requires_grad_(),
            latent_posterior.covariance_cholesky.detach().requires_grad_(),
            observation_posterior.ard.shape.detach().requires_grad_(),
            observation_posterior.ard.rate.detach().requires_grad_(),
            observation_posterior.offset.mean.detach().requires_grad_(),
            observation_posterior.noise_precision.shape.detach().requires_grad_(),
            observation_posterior.noise_precision.rate.detach().requires_grad_(),
        )

        assert torch.autograd.gradcheck(_loading_update_for_gradcheck, inputs)


class TestUpdateLoadingPosteriorValidation:
    """Tests for loading-update input validation."""

    @pytest.mark.parametrize(
        ("field", "value", "match"),
        [
            ("observations", object(), "observations must be a"),
            (
                "observations",
                torch.ones(3, 5, dtype=torch.int64),
                "floating-point tensor",
            ),
            (
                "observation_posterior",
                object(),
                "observation_posterior must be a",
            ),
            ("latent_posterior", object(), "latent_posterior must be a"),
        ],
    )
    def test_rejects_invalid_input_types(
        self,
        field: str,
        value: object,
        match: str,
    ) -> None:
        """Each input must have its prescribed tensor or posterior type."""
        inputs = {
            "observations": _make_observations(),
            "observation_posterior": _make_observation_posterior(),
            "latent_posterior": _make_latent_posterior(),
        }
        inputs[field] = value

        with pytest.raises(TypeError, match=match):
            update_loading_posterior(**inputs)  # type: ignore[arg-type]

    @pytest.mark.parametrize(
        ("observations", "match"),
        [
            (torch.ones(5), "must have shape"),
            (torch.ones(2, 3, 5), "must have shape"),
            (torch.ones(0, 5), "at least one sample"),
            (torch.ones(3, 4), "same observation_dim"),
        ],
    )
    def test_rejects_incompatible_observation_shape(
        self,
        observations: torch.Tensor,
        match: str,
    ) -> None:
        """Observations must follow the feature-last static shape contract."""
        with pytest.raises(ValueError, match=match):
            update_loading_posterior(
                observations.to(torch.float64),
                _make_observation_posterior(),
                _make_latent_posterior(),
            )

    def test_rejects_mismatched_sample_count(self) -> None:
        """Observations and latent posterior must describe the same samples."""
        with pytest.raises(ValueError, match="same n_samples"):
            update_loading_posterior(
                _make_observations(),
                _make_observation_posterior(),
                _make_latent_posterior(n_samples=2),
            )

    def test_rejects_mismatched_latent_dimension(self) -> None:
        """Observation and latent posteriors must share one latent space."""
        with pytest.raises(ValueError, match="same latent_dim"):
            update_loading_posterior(
                _make_observations(),
                _make_observation_posterior(),
                _make_latent_posterior(latent_dim=3),
            )

    @pytest.mark.parametrize("mismatch", ["observation", "latent"])
    def test_rejects_mismatched_dtype(self, mismatch: str) -> None:
        """All update inputs must share one numerical dtype."""
        observation_dtype = (
            torch.float32 if mismatch == "observation" else torch.float64
        )
        latent_dtype = torch.float32 if mismatch == "latent" else torch.float64

        with pytest.raises(ValueError, match="identical dtypes"):
            update_loading_posterior(
                _make_observations(),
                _make_observation_posterior(dtype=observation_dtype),
                _make_latent_posterior(dtype=latent_dtype),
            )

    @pytest.mark.parametrize("mismatch", ["observation", "latent"])
    def test_rejects_mismatched_device(self, mismatch: str) -> None:
        """All update inputs must reside on one device."""
        observation_device = "meta" if mismatch == "observation" else "cpu"
        latent_device = "meta" if mismatch == "latent" else "cpu"

        with pytest.raises(ValueError, match="same device"):
            update_loading_posterior(
                _make_observations(),
                _make_observation_posterior(device=observation_device),
                _make_latent_posterior(device=latent_device),
            )
