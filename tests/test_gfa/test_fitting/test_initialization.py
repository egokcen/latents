"""Test Group Factor Analysis variational initialization."""

import math
from dataclasses import replace

import pytest
import torch

from latents.data import GroupLayout
from latents.gfa.fitting.variational import GFAVariationalState
from latents.gfa.functional import gfa_cavi_step, gfa_elbo
from latents.gfa.fitting.initialization import initialize_gfa_variational_state
from latents.observation.gaussian import BayesianGaussianObservationPrior


def _make_observations(
    *,
    dtype: torch.dtype = torch.float64,
    device: torch.device | str = "cpu",
) -> torch.Tensor:
    """Construct finite feature-last observations with nonzero variances."""
    return torch.tensor(
        [
            [1.0, -0.5, 0.2, 0.7, -1.0],
            [0.3, 0.8, -0.4, 1.2, 0.1],
            [-0.2, 0.4, 1.1, -0.6, 0.5],
            [0.8, -0.1, 0.5, 0.2, 1.0],
        ],
        dtype=dtype,
        device=device,
    )


def _make_prior(
    *,
    dtype: torch.dtype = torch.float64,
    device: torch.device | str = "cpu",
    loading_mask: torch.Tensor | None = None,
) -> BayesianGaussianObservationPrior:
    """Construct a prior for focused initialization tests."""
    prior = BayesianGaussianObservationPrior.homogeneous(
        group_layout=GroupLayout((3, 2)),
        latent_dim=3,
        ard_shape=1.5,
        ard_rate=2.5,
        offset_precision=4.0,
        noise_precision_shape=2.0,
        noise_precision_rate=1.0,
        dtype=dtype,
        device=device,
    )
    if loading_mask is None:
        return prior
    return replace(prior, loading_mask=loading_mask.to(device=device))


def _make_generator(
    seed: int = 123,
    *,
    device: torch.device | str = "cpu",
) -> torch.Generator:
    """Construct an independently seeded generator."""
    return torch.Generator(device=device).manual_seed(seed)


def _variational_tensors(
    variational_state: GFAVariationalState,
) -> tuple[torch.Tensor, ...]:
    """Collect initialized posterior tensors for exact comparisons."""
    observation_posterior = variational_state.observation_posterior
    latent_posterior = variational_state.latent_posterior
    return (
        observation_posterior.loading.mean,
        observation_posterior.loading.covariance_factor,
        observation_posterior.ard.shape,
        observation_posterior.ard.rate,
        observation_posterior.offset.mean,
        observation_posterior.offset.std,
        observation_posterior.noise_precision.shape,
        observation_posterior.noise_precision.rate,
        latent_posterior.mean,
        latent_posterior.covariance_cholesky,
    )


class TestInitializeGFAVariationalState:
    """Tests for moment-balanced variational initialization."""

    @pytest.mark.parametrize(
        ("latent_fraction", "loading_fraction"),
        [(0.5, 0.5), (0.25, 0.75)],
    )
    def test_matches_direct_moment_balanced_calculation(
        self,
        latent_fraction: float,
        loading_fraction: float,
    ) -> None:
        """Initialized parameters follow the documented moment allocation."""
        observations = _make_observations()
        prior = _make_prior()
        generator = _make_generator()
        reference_generator = _make_generator()

        variational_state = initialize_gfa_variational_state(
            observations,
            prior,
            generator=generator,
            latent_covariance_fraction=latent_fraction,
            loading_covariance_fraction=loading_fraction,
        )

        offset_mean = observations.mean(dim=0)
        centered = observations - offset_mean
        feature_variance = centered.square().sum(dim=0) / (observations.shape[0] - 1)
        group_variance = torch.stack(
            tuple(
                feature_variance[group_slice].mean()
                for group_slice in prior.group_layout.slices
            )
        )
        group_loading_second_moment = group_variance / prior.latent_dim
        # Repeat each group scale for its observation rows:
        # (n_groups,) -> (observation_dim, 1)
        observation_loading_second_moment = torch.cat(
            tuple(
                group_loading_second_moment[group_index].expand(group_dim, 1)
                for group_index, group_dim in enumerate(prior.group_layout.dims)
            )
        )

        expected_latent_mean = math.sqrt(1 - latent_fraction) * torch.randn(
            observations.shape[0],
            prior.latent_dim,
            dtype=observations.dtype,
            generator=reference_generator,
        )
        expected_loading_mean = torch.sqrt(
            (1 - loading_fraction) * observation_loading_second_moment
        ) * torch.randn(
            prior.observation_dim,
            prior.latent_dim,
            dtype=observations.dtype,
            generator=reference_generator,
        )
        expected_loading_factor = torch.diag_embed(
            torch.sqrt(loading_fraction * observation_loading_second_moment).expand(
                -1, prior.latent_dim
            )
        )

        observation_posterior = variational_state.observation_posterior
        latent_posterior = variational_state.latent_posterior
        torch.testing.assert_close(latent_posterior.mean, expected_latent_mean)
        torch.testing.assert_close(
            latent_posterior.covariance_cholesky,
            math.sqrt(latent_fraction)
            * torch.eye(prior.latent_dim, dtype=observations.dtype),
        )
        torch.testing.assert_close(
            observation_posterior.loading.mean,
            expected_loading_mean,
        )
        torch.testing.assert_close(
            observation_posterior.loading.covariance_factor,
            expected_loading_factor,
        )
        torch.testing.assert_close(observation_posterior.offset.mean, offset_mean)
        expected_noise_shape = prior.noise_precision_shape + 0.5 * observations.shape[0]
        expected_noise_rate = expected_noise_shape * feature_variance
        torch.testing.assert_close(
            observation_posterior.noise_precision.shape,
            expected_noise_shape,
        )
        torch.testing.assert_close(
            observation_posterior.noise_precision.rate,
            expected_noise_rate,
        )
        # Each sample adds its expected noise precision to the Gaussian
        # conditional precision of the shared observation offset.
        expected_noise_precision = expected_noise_shape / expected_noise_rate
        expected_offset_std = (
            prior.offset_precision + observations.shape[0] * expected_noise_precision
        ).rsqrt()
        torch.testing.assert_close(
            observation_posterior.offset.std,
            expected_offset_std,
        )

        loading_energy = observation_posterior.loading.second_moment.diagonal(
            dim1=-2,
            dim2=-1,
        )
        expected_ard_shape = torch.stack(
            tuple(
                prior.ard_shape[group_index] + 0.5 * group_dim
                for group_index, group_dim in enumerate(prior.group_layout.dims)
            )
        )
        expected_ard_rate = prior.ard_rate + 0.5 * torch.stack(
            tuple(
                loading_energy[group_slice].sum(dim=0)
                for group_slice in prior.group_layout.slices
            )
        )
        torch.testing.assert_close(observation_posterior.ard.shape, expected_ard_shape)
        torch.testing.assert_close(observation_posterior.ard.rate, expected_ard_rate)

    def test_is_reproducible_with_equally_seeded_generators(self) -> None:
        """Equal generator states produce equal variational states."""
        observations = _make_observations()
        prior = _make_prior()

        first = initialize_gfa_variational_state(
            observations,
            prior,
            generator=_make_generator(57),
        )
        second = initialize_gfa_variational_state(
            observations,
            prior,
            generator=_make_generator(57),
        )

        for first_tensor, second_tensor in zip(
            _variational_tensors(first),
            _variational_tensors(second),
            strict=True,
        ):
            torch.testing.assert_close(first_tensor, second_tensor)

    def test_seed_changes_randomized_means(self) -> None:
        """Different seeds alter latent and loading means."""
        observations = _make_observations()
        prior = _make_prior()

        first = initialize_gfa_variational_state(
            observations,
            prior,
            generator=_make_generator(11),
        )
        second = initialize_gfa_variational_state(
            observations,
            prior,
            generator=_make_generator(12),
        )

        assert not torch.equal(
            first.latent_posterior.mean, second.latent_posterior.mean
        )
        assert not torch.equal(
            first.observation_posterior.loading.mean,
            second.observation_posterior.loading.mean,
        )
        torch.testing.assert_close(
            first.latent_posterior.covariance_cholesky,
            second.latent_posterior.covariance_cholesky,
        )
        torch.testing.assert_close(
            first.observation_posterior.loading.covariance_factor,
            second.observation_posterior.loading.covariance_factor,
        )

    def test_enforces_structural_loading_mask(self) -> None:
        """Inactive loading and ARD blocks remain exact structural zeros."""
        loading_mask = torch.tensor(
            [[True, False, True], [False, False, False]],
        )
        prior = _make_prior(loading_mask=loading_mask)

        variational_state = initialize_gfa_variational_state(
            _make_observations(),
            prior,
            generator=_make_generator(),
        )

        observation_posterior = variational_state.observation_posterior
        loading_posterior = observation_posterior.loading
        observation_mask = loading_posterior.observation_loading_mask
        # Apply each observation row's activity pattern to the two latent axes
        # of its covariance factor.
        factor_mask = observation_mask.unsqueeze(-1) & observation_mask.unsqueeze(-2)
        assert torch.count_nonzero(loading_posterior.mean[~observation_mask]) == 0
        assert (
            torch.count_nonzero(loading_posterior.covariance_factor[~factor_mask]) == 0
        )
        assert torch.equal(
            observation_posterior.ard.shape[~loading_mask],
            torch.ones_like(observation_posterior.ard.shape[~loading_mask]),
        )
        assert torch.equal(
            observation_posterior.ard.rate[~loading_mask],
            torch.ones_like(observation_posterior.ard.rate[~loading_mask]),
        )

    @pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
    def test_returns_finite_state_and_elbo(self, dtype: torch.dtype) -> None:
        """Every posterior parameter and the initial ELBO are finite."""
        observations = _make_observations(dtype=dtype)
        prior = _make_prior(dtype=dtype)
        variational_state = initialize_gfa_variational_state(
            observations,
            prior,
            generator=_make_generator(),
        )

        for tensor in _variational_tensors(variational_state):
            assert torch.all(torch.isfinite(tensor))
            assert tensor.dtype == dtype
            assert tensor.device.type == "cpu"
        assert torch.isfinite(gfa_elbo(observations, variational_state, prior))

    def test_constant_dimension_remains_finite(self) -> None:
        """The variance guard keeps constant observed dimensions valid."""
        observations = _make_observations()
        observations[:, 0] = 2.0
        prior = _make_prior()

        variational_state = initialize_gfa_variational_state(
            observations,
            prior,
            generator=_make_generator(),
        )

        for tensor in _variational_tensors(variational_state):
            assert torch.all(torch.isfinite(tensor))
        assert torch.isfinite(gfa_elbo(observations, variational_state, prior))

    def test_rank_deficient_data_remains_finite(self) -> None:
        """Rank deficiency does not require a full covariance factorization."""
        sample_coordinate = torch.arange(1, 5, dtype=torch.float64).unsqueeze(-1)
        feature_scale = torch.arange(1, 6, dtype=torch.float64).unsqueeze(0)
        # Every feature is a multiple of one sample coordinate. The empirical
        # observation covariance has rank one, but all marginal variances are
        # positive and sufficient for this initialization policy.
        observations = sample_coordinate * feature_scale
        prior = _make_prior()

        variational_state = initialize_gfa_variational_state(
            observations,
            prior,
            generator=_make_generator(),
        )

        for tensor in _variational_tensors(variational_state):
            assert torch.all(torch.isfinite(tensor))
        assert torch.isfinite(gfa_elbo(observations, variational_state, prior))

    def test_complete_cavi_cycle_remains_finite(self) -> None:
        """The initialized state supports the complete coordinate cycle."""
        observations = _make_observations()
        prior = _make_prior()
        variational_state = initialize_gfa_variational_state(
            observations,
            prior,
            generator=_make_generator(),
        )

        updated_variational_state = gfa_cavi_step(
            observations,
            variational_state,
            prior,
        )

        for tensor in _variational_tensors(updated_variational_state):
            assert torch.all(torch.isfinite(tensor))
        assert torch.isfinite(gfa_elbo(observations, updated_variational_state, prior))

    def test_does_not_mutate_data_or_prior(self) -> None:
        """Initialization leaves observations and prior tensors unchanged."""
        observations = _make_observations()
        prior = _make_prior()
        source_tensors = (
            observations,
            prior.ard_shape,
            prior.ard_rate,
            prior.offset_precision,
            prior.noise_precision_shape,
            prior.noise_precision_rate,
            prior.loading_mask,
        )
        original_values = tuple(tensor.clone() for tensor in source_tensors)

        initialize_gfa_variational_state(
            observations,
            prior,
            generator=_make_generator(),
        )

        for tensor, original in zip(source_tensors, original_values, strict=True):
            torch.testing.assert_close(tensor, original)


class TestInitializeGFAVariationalStateValidation:
    """Tests for variational-initialization input validation."""

    @pytest.mark.parametrize(
        ("field", "value", "match"),
        [
            ("observations", object(), "observations must be a torch.Tensor"),
            (
                "observations",
                torch.ones(4, 5, dtype=torch.int64),
                "floating-point tensor",
            ),
            (
                "observation_prior",
                object(),
                "observation_prior must be a BayesianGaussianObservationPrior",
            ),
            ("generator", object(), "generator must be a torch.Generator"),
        ],
    )
    def test_rejects_invalid_input_types(
        self,
        field: str,
        value: object,
        match: str,
    ) -> None:
        """Each input must have its prescribed tensor or probabilistic type."""
        inputs = {
            "observations": _make_observations(),
            "observation_prior": _make_prior(),
            "generator": _make_generator(),
        }
        inputs[field] = value

        with pytest.raises(TypeError, match=match):
            initialize_gfa_variational_state(**inputs)  # type: ignore[arg-type]

    @pytest.mark.parametrize(
        ("field", "value"),
        [
            ("latent_covariance_fraction", "0.5"),
            ("loading_covariance_fraction", 1),
        ],
    )
    def test_rejects_non_numeric_covariance_fractions(
        self,
        field: str,
        value: object,
    ) -> None:
        """Covariance fractions must be Python floats."""
        inputs = {
            "observations": _make_observations(),
            "observation_prior": _make_prior(),
            "generator": _make_generator(),
            field: value,
        }

        with pytest.raises(TypeError, match=f"{field} must be a float"):
            initialize_gfa_variational_state(**inputs)  # type: ignore[arg-type]

    @pytest.mark.parametrize("value", [0.0, 1.0, -0.1, 1.1, torch.inf])
    @pytest.mark.parametrize(
        "field",
        ["latent_covariance_fraction", "loading_covariance_fraction"],
    )
    def test_rejects_invalid_covariance_fraction_values(
        self,
        field: str,
        value: float,
    ) -> None:
        """Covariance fractions must lie inside the unit interval."""
        inputs = {
            "observations": _make_observations(),
            "observation_prior": _make_prior(),
            "generator": _make_generator(),
            field: value,
        }

        with pytest.raises(ValueError, match="strictly between zero and one"):
            initialize_gfa_variational_state(**inputs)

    @pytest.mark.parametrize(
        ("observations", "match"),
        [
            (torch.ones(5), "must have shape"),
            (torch.ones(2, 3, 5), "must have shape"),
            (torch.ones(1, 5), "at least two samples"),
            (torch.ones(3, 4), "same observation_dim"),
        ],
    )
    def test_rejects_incompatible_observation_shape(
        self,
        observations: torch.Tensor,
        match: str,
    ) -> None:
        """Observations must provide enough samples and match the prior."""
        with pytest.raises(ValueError, match=match):
            initialize_gfa_variational_state(
                observations.to(torch.float64),
                _make_prior(),
                generator=_make_generator(),
            )

    def test_rejects_mismatched_dtype(self) -> None:
        """Observations and prior must share one dtype."""
        with pytest.raises(ValueError, match="identical dtypes"):
            initialize_gfa_variational_state(
                _make_observations(dtype=torch.float32),
                _make_prior(),
                generator=_make_generator(),
            )

    def test_rejects_mismatched_device(self) -> None:
        """Observations and prior must reside on one device."""
        with pytest.raises(ValueError, match="same device"):
            initialize_gfa_variational_state(
                _make_observations(),
                _make_prior(device="meta"),
                generator=_make_generator(),
            )

    def test_rejects_generator_on_another_device(self) -> None:
        """Random draws require a generator on the observation device."""
        with pytest.raises(ValueError, match="generator and observations"):
            initialize_gfa_variational_state(
                _make_observations(device="meta"),
                _make_prior(device="meta"),
                generator=_make_generator(),
            )

    @pytest.mark.parametrize("value", [torch.nan, torch.inf, -torch.inf])
    def test_rejects_non_finite_observations(self, value: float) -> None:
        """Every observed value must be finite."""
        observations = _make_observations()
        observations[0, 0] = value

        with pytest.raises(ValueError, match="only finite values"):
            initialize_gfa_variational_state(
                observations,
                _make_prior(),
                generator=_make_generator(),
            )
