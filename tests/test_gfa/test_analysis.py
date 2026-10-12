"""Test Group Factor Analysis (GFA) analysis utilities."""

from collections.abc import Callable
from dataclasses import replace

import pytest
import torch

from latents.data import GroupLayout
from latents.distributions import DiagonalGaussianPosterior, GammaPosterior
from latents.gfa.analysis import (
    DimensionalityResult,
    PairwiseDimensionalityResult,
    analyze_dimensionality,
    analyze_pairwise_dimensionality,
    group_noise_variance,
    shared_variance_fraction,
    signal_to_noise_ratio,
    significant_latent_mask,
    total_variance_fraction,
)
from latents.observation.gaussian import (
    BayesianGaussianObservationPosterior,
    GaussianLoadingPosterior,
)


def _make_observation_posterior(
    *,
    dtype: torch.dtype = torch.float64,
) -> BayesianGaussianObservationPosterior:
    """Construct a posterior with analytically tractable group statistics."""
    loading = GaussianLoadingPosterior(
        group_layout=GroupLayout((2, 1)),
        mean=torch.tensor(
            [[1.0, 0.0], [0.0, 2.0], [3.0, 4.0]],
            dtype=dtype,
        ),
        covariance_factor=torch.tensor(
            [
                [[1.0, 0.0], [0.0, 2.0]],
                [[2.0, 0.0], [0.0, 1.0]],
                [[1.0, 0.0], [0.0, 3.0]],
            ],
            dtype=dtype,
        ),
        loading_mask=torch.ones(2, 2, dtype=torch.bool),
    )
    return BayesianGaussianObservationPosterior(
        loading=loading,
        ard=GammaPosterior(
            shape=torch.full((2, 2), 2.0, dtype=dtype),
            rate=torch.ones(2, 2, dtype=dtype),
        ),
        offset=DiagonalGaussianPosterior(
            mean=torch.zeros(3, dtype=dtype),
            std=torch.ones(3, dtype=dtype),
        ),
        noise_precision=GammaPosterior(
            shape=torch.tensor([3.0, 5.0, 2.0], dtype=dtype),
            rate=torch.tensor([2.0, 4.0, 3.0], dtype=dtype),
        ),
    )


def _make_dimensionality_result(
    *,
    shared_variance_fraction: torch.Tensor | None = None,
) -> DimensionalityResult:
    """Construct a three-group result with known dimensionality overlaps."""
    significant_latent_mask = torch.tensor(
        [
            [True, True, True, False, True],
            [True, True, False, True, False],
            [True, False, True, True, False],
        ],
    )
    if shared_variance_fraction is None:
        shared_variance_fraction = torch.tensor(
            [
                [0.1, 0.2, 0.3, 0.0, 0.4],
                [0.2, 0.3, 0.0, 0.5, 0.0],
                [0.25, 0.0, 0.35, 0.4, 0.0],
            ],
            dtype=torch.float64,
        )

    # Group latent-membership patterns are transposed so each latent variable
    # can be assigned to one distinct dimensionality type.
    dimension_types, type_indices, counts = torch.unique(
        significant_latent_mask.T,
        dim=0,
        return_inverse=True,
        return_counts=True,
    )
    shared_variance_fraction_by_type = shared_variance_fraction.new_zeros(
        dimension_types.shape[0],
        significant_latent_mask.shape[0],
    ).index_add(0, type_indices, shared_variance_fraction.T)

    return DimensionalityResult(
        group_layout=GroupLayout((2, 3, 4)),
        method="posterior_mean",
        shared_variance_threshold=0.02,
        signal_to_noise_ratio_threshold=0.001,
        shared_variance=shared_variance_fraction,
        shared_variance_fraction=shared_variance_fraction,
        signal_to_noise_ratio=torch.ones(
            3,
            dtype=shared_variance_fraction.dtype,
            device=shared_variance_fraction.device,
        ),
        significant_latent_mask=significant_latent_mask.to(
            device=shared_variance_fraction.device,
        ),
        dimension_types=dimension_types.to(device=shared_variance_fraction.device),
        counts=counts.to(device=shared_variance_fraction.device),
        shared_variance_fraction_by_type=shared_variance_fraction_by_type,
    )


class TestGroupNoiseVariance:
    """Tests for groupwise observation-noise variance."""

    def test_posterior_predictive_sums_expected_noise_variances(self) -> None:
        """Posterior-predictive noise sums expected reciprocal precisions."""
        posterior = _make_observation_posterior()

        result = group_noise_variance(posterior, method="posterior_predictive")

        # E[1 / precision] is [1, 1, 3] across observation dimensions.
        expected = torch.tensor([2.0, 3.0], dtype=torch.float64)
        torch.testing.assert_close(result, expected)

    def test_defaults_to_posterior_predictive(self) -> None:
        """The omitted method selects the posterior-predictive calculation."""
        posterior = _make_observation_posterior()

        default = group_noise_variance(posterior)
        explicit = group_noise_variance(posterior, method="posterior_predictive")

        torch.testing.assert_close(default, explicit)

    def test_posterior_mean_uses_reciprocal_mean_precisions(self) -> None:
        """The point-estimate method inverts each posterior mean precision."""
        posterior = _make_observation_posterior()

        result = group_noise_variance(posterior, method="posterior_mean")

        # 1 / E[precision] is [2/3, 4/5, 3/2] across observations.
        expected = torch.tensor([22.0 / 15.0, 3.0 / 2.0], dtype=torch.float64)
        torch.testing.assert_close(result, expected)

    def test_predictive_variance_is_infinite_for_divergent_moment(self) -> None:
        """A single divergent observation makes its group variance infinite."""
        posterior = _make_observation_posterior()
        posterior = BayesianGaussianObservationPosterior(
            loading=posterior.loading,
            ard=posterior.ard,
            offset=posterior.offset,
            noise_precision=GammaPosterior(
                shape=torch.tensor([1.0, 5.0, 2.0], dtype=torch.float64),
                rate=posterior.noise_precision.rate,
            ),
        )

        result = group_noise_variance(posterior)

        assert torch.isinf(result[0])
        torch.testing.assert_close(result[1], torch.tensor(3.0, dtype=torch.float64))


class TestSignalToNoiseRatio:
    """Tests for groupwise signal-to-noise ratios."""

    def test_posterior_predictive_uses_expected_signal_and_noise(self) -> None:
        """Posterior-predictive ratios include loading and precision uncertainty."""
        posterior = _make_observation_posterior()

        result = signal_to_noise_ratio(posterior, method="posterior_predictive")

        # Expected loading energies sum to [15, 35] across latent variables.
        expected = torch.tensor([15.0 / 2.0, 35.0 / 3.0], dtype=torch.float64)
        torch.testing.assert_close(result, expected)

    def test_defaults_to_posterior_predictive(self) -> None:
        """The omitted method selects the posterior-predictive calculation."""
        posterior = _make_observation_posterior()

        default = signal_to_noise_ratio(posterior)
        explicit = signal_to_noise_ratio(posterior, method="posterior_predictive")

        torch.testing.assert_close(default, explicit)

    def test_posterior_mean_uses_point_estimates_for_signal_and_noise(self) -> None:
        """The point-estimate ratio excludes posterior loading uncertainty."""
        posterior = _make_observation_posterior()

        result = signal_to_noise_ratio(posterior, method="posterior_mean")

        # Squared mean loading energies sum to [5, 25] across latent variables.
        expected = torch.tensor([75.0 / 22.0, 50.0 / 3.0], dtype=torch.float64)
        torch.testing.assert_close(result, expected)

    @pytest.mark.parametrize("method", ["posterior_predictive", "posterior_mean"])
    def test_preserves_autograd(self, method: str) -> None:
        """Both posterior summaries retain finite parameter gradients."""
        posterior = _make_observation_posterior()
        loading_mean = posterior.loading.mean.detach().requires_grad_()
        precision_shape = posterior.noise_precision.shape.detach().requires_grad_()
        precision_rate = posterior.noise_precision.rate.detach().requires_grad_()
        posterior = BayesianGaussianObservationPosterior(
            loading=GaussianLoadingPosterior(
                group_layout=posterior.group_layout,
                mean=loading_mean,
                covariance_factor=posterior.loading.covariance_factor,
                loading_mask=posterior.loading.loading_mask,
            ),
            ard=posterior.ard,
            offset=posterior.offset,
            noise_precision=GammaPosterior(
                shape=precision_shape,
                rate=precision_rate,
            ),
        )

        objective = signal_to_noise_ratio(posterior, method=method).sum()
        gradients = torch.autograd.grad(
            objective,
            (loading_mean, precision_shape, precision_rate),
        )

        for gradient in gradients:
            assert torch.isfinite(gradient).all()

    @pytest.mark.parametrize("function", [group_noise_variance, signal_to_noise_ratio])
    def test_rejects_unsupported_method(
        self,
        function: Callable[..., torch.Tensor],
    ) -> None:
        """Posterior summaries reject unknown calculation methods."""
        with pytest.raises(ValueError, match="method must be either"):
            function(_make_observation_posterior(), method="unsupported")


class TestSharedVarianceFraction:
    """Tests for groupwise shared-variance normalization."""

    @pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
    def test_matches_independent_groupwise_calculation(
        self,
        dtype: torch.dtype,
    ) -> None:
        """Fractions agree with direct normalization within each group."""
        shared_variance = torch.tensor(
            [[1.0, 3.0, 0.0], [2.0, 2.0, 4.0]],
            dtype=dtype,
        )
        expected = torch.tensor(
            [[0.25, 0.75, 0.0], [0.25, 0.25, 0.5]],
            dtype=dtype,
        )

        fraction = shared_variance_fraction(shared_variance)

        torch.testing.assert_close(fraction, expected)
        torch.testing.assert_close(
            fraction.sum(dim=-1),
            torch.ones(2, dtype=dtype),
        )
        assert fraction.dtype == dtype
        assert fraction.device == shared_variance.device
        assert fraction[0, 2] == 0

    def test_zero_total_produces_zero_values_and_finite_gradients(self) -> None:
        """A group without shared variance remains finite under autograd."""
        shared_variance = torch.tensor(
            [[1.0, 3.0], [0.0, 0.0]],
            dtype=torch.float64,
            requires_grad=True,
        )

        fraction = shared_variance_fraction(shared_variance)
        gradient = torch.autograd.grad(fraction.square().sum(), shared_variance)[0]

        assert torch.count_nonzero(fraction[1]) == 0
        assert torch.all(torch.isfinite(fraction))
        assert torch.all(torch.isfinite(gradient))
        assert torch.count_nonzero(gradient[1]) == 0

    @pytest.mark.parametrize(
        "value",
        [object(), torch.ones(1, 2, dtype=torch.int64)],
    )
    def test_requires_floating_point_tensor(self, value: object) -> None:
        """Shared variance must be a floating-point tensor."""
        with pytest.raises(TypeError, match=r"floating-point|torch.Tensor"):
            shared_variance_fraction(value)  # type: ignore[arg-type]

    @pytest.mark.parametrize(
        "value",
        [torch.tensor([1.0, 2.0]), torch.empty(0, 2)],
    )
    def test_requires_nonempty_matrix(self, value: torch.Tensor) -> None:
        """Shared variance must contain group and latent dimensions."""
        with pytest.raises(ValueError, match="n_groups, latent_dim"):
            shared_variance_fraction(value)


class TestTotalVarianceFraction:
    """Tests for latent contributions to total group variance."""

    @pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
    def test_normalizes_by_shared_and_noise_variance(
        self,
        dtype: torch.dtype,
    ) -> None:
        """Each latent contribution uses the full group variance denominator."""
        shared_variance = torch.tensor(
            [[1.0, 3.0], [2.0, 2.0]],
            dtype=dtype,
        )
        noise_variance = torch.tensor([4.0, 1.0], dtype=dtype)

        fraction = total_variance_fraction(shared_variance, noise_variance)

        expected = torch.tensor(
            [[1.0 / 8.0, 3.0 / 8.0], [2.0 / 5.0, 2.0 / 5.0]],
            dtype=dtype,
        )
        torch.testing.assert_close(fraction, expected)
        # The remaining fractions, [1/2, 1/5], belong to observation noise.
        torch.testing.assert_close(
            fraction.sum(dim=-1),
            torch.tensor([0.5, 0.8], dtype=dtype),
        )
        assert fraction.dtype == dtype
        assert fraction.device == shared_variance.device

    def test_zero_total_produces_zero_values_and_finite_gradients(self) -> None:
        """A group without shared or noise variance remains finite under autograd."""
        shared_variance = torch.tensor(
            [[1.0, 3.0], [0.0, 0.0]],
            dtype=torch.float64,
            requires_grad=True,
        )
        noise_variance = torch.tensor(
            [4.0, 0.0],
            dtype=torch.float64,
            requires_grad=True,
        )

        fraction = total_variance_fraction(shared_variance, noise_variance)
        gradients = torch.autograd.grad(
            fraction.square().sum(),
            (shared_variance, noise_variance),
        )

        assert torch.count_nonzero(fraction[1]) == 0
        assert torch.all(torch.isfinite(fraction))
        for gradient in gradients:
            assert torch.all(torch.isfinite(gradient))
        assert torch.count_nonzero(gradients[0][1]) == 0
        assert gradients[1][1] == 0

    @pytest.mark.parametrize(
        "value",
        [object(), torch.ones(2, dtype=torch.int64)],
    )
    def test_requires_floating_point_noise_tensor(self, value: object) -> None:
        """Group noise variance must be a floating-point tensor."""
        with pytest.raises(TypeError, match=r"floating-point|torch.Tensor"):
            total_variance_fraction(
                torch.ones(2, 3),
                value,  # type: ignore[arg-type]
            )

    @pytest.mark.parametrize("noise_shape", [(2, 1), (3,)])
    def test_requires_one_noise_value_per_group(
        self,
        noise_shape: tuple[int, ...],
    ) -> None:
        """Noise variance must be a vector aligned with the group axis."""
        with pytest.raises(ValueError, match="n_groups"):
            total_variance_fraction(
                torch.ones(2, 3),
                torch.ones(noise_shape),
            )

    def test_requires_matching_dtypes(self) -> None:
        """Shared and noise variance tensors must use the same dtype."""
        with pytest.raises(ValueError, match="identical dtypes"):
            total_variance_fraction(
                torch.ones(2, 3, dtype=torch.float32),
                torch.ones(2, dtype=torch.float64),
            )

    def test_requires_matching_devices(self) -> None:
        """Shared and noise variance tensors must reside on the same device."""
        with pytest.raises(ValueError, match="same device"):
            total_variance_fraction(
                torch.ones(2, 3),
                torch.ones(2, device="meta"),
            )


class TestAnalyzeDimensionality:
    """Tests for posterior dimensionality analysis."""

    def test_identifies_observed_types_and_aggregates_shared_variance(self) -> None:
        """Observed significance patterns define counts and variance summaries."""
        posterior = _make_observation_posterior()

        result = analyze_dimensionality(
            posterior,
            shared_variance_threshold=0.35,
        )

        # Expected loading energy is [[6, 9], [10, 25]], giving significance
        # patterns [True, False] and [True, True] across the two latents.
        expected_mask = torch.tensor([[True, True], [False, True]])
        expected_types = torch.tensor([[True, False], [True, True]])
        expected_fraction_by_type = torch.tensor(
            [[2.0 / 5.0, 2.0 / 7.0], [3.0 / 5.0, 5.0 / 7.0]],
            dtype=torch.float64,
        )

        assert torch.equal(result.significant_latent_mask, expected_mask)
        assert torch.equal(result.dimension_types, expected_types)
        assert torch.equal(result.counts, torch.tensor([1, 1]))
        torch.testing.assert_close(
            result.shared_variance_fraction_by_type,
            expected_fraction_by_type,
        )

    def test_returns_only_dimension_types_present_in_the_model(self) -> None:
        """Unobserved Boolean group-membership patterns are omitted."""
        result = analyze_dimensionality(
            _make_observation_posterior(),
            shared_variance_threshold=0.35,
        )

        assert result.dimension_types.shape == (2, 2)
        assert result.counts.sum() == 2

    def test_posterior_predictive_uses_expected_loading_energy(self) -> None:
        """The predictive method includes loading posterior uncertainty."""
        posterior = _make_observation_posterior()

        result = analyze_dimensionality(
            posterior,
            method="posterior_predictive",
        )

        expected_shared_variance = torch.tensor(
            [[6.0, 9.0], [10.0, 25.0]],
            dtype=torch.float64,
        )
        torch.testing.assert_close(result.shared_variance, expected_shared_variance)

    def test_posterior_mean_uses_squared_mean_loading_energy(self) -> None:
        """The mean method excludes loading posterior uncertainty."""
        posterior = _make_observation_posterior()

        result = analyze_dimensionality(
            posterior,
            method="posterior_mean",
        )

        expected_shared_variance = torch.tensor(
            [[1.0, 4.0], [9.0, 16.0]],
            dtype=torch.float64,
        )
        torch.testing.assert_close(result.shared_variance, expected_shared_variance)

    def test_signal_to_noise_threshold_excludes_low_ratio_groups(self) -> None:
        """The groupwise ratio gate disables all latent variables below threshold."""
        result = analyze_dimensionality(
            _make_observation_posterior(),
            shared_variance_threshold=0.2,
            signal_to_noise_ratio_threshold=5.0,
            method="posterior_mean",
        )

        # Group 0 has posterior-mean SNR 75/22 < 5; group 1 has SNR 50/3 > 5.
        assert torch.count_nonzero(result.significant_latent_mask[0]) == 0
        assert torch.all(result.significant_latent_mask[1])

    def test_thresholds_are_inclusive(self) -> None:
        """Values equal to either threshold remain significant."""
        result = analyze_dimensionality(
            _make_observation_posterior(),
            shared_variance_threshold=0.4,
            signal_to_noise_ratio_threshold=7.5,
        )

        assert result.significant_latent_mask[0, 0]

    def test_continuous_statistics_preserve_autograd(self) -> None:
        """Continuous result fields remain connected to posterior parameters."""
        posterior = _make_observation_posterior()
        loading_mean = posterior.loading.mean.detach().requires_grad_()
        posterior = BayesianGaussianObservationPosterior(
            loading=GaussianLoadingPosterior(
                group_layout=posterior.group_layout,
                mean=loading_mean,
                covariance_factor=posterior.loading.covariance_factor,
                loading_mask=posterior.loading.loading_mask,
            ),
            ard=posterior.ard,
            offset=posterior.offset,
            noise_precision=posterior.noise_precision,
        )

        result = analyze_dimensionality(posterior)
        objective = result.shared_variance_fraction_by_type.square().sum()
        gradient = torch.autograd.grad(objective, loading_mean)[0]

        assert torch.isfinite(gradient).all()

    @pytest.mark.parametrize(
        "threshold",
        [-0.1, float("inf")],
    )
    def test_rejects_invalid_signal_to_noise_ratio_threshold(
        self,
        threshold: float,
    ) -> None:
        """Signal-to-noise thresholds must be finite and nonnegative."""
        with pytest.raises(ValueError, match="finite and nonnegative"):
            analyze_dimensionality(
                _make_observation_posterior(),
                signal_to_noise_ratio_threshold=threshold,
            )


class TestDimensionalityResult:
    """Tests for the typed dimensionality-analysis result."""

    def test_records_group_layout(self) -> None:
        """Results retain the observation-group layout used by the analysis."""
        posterior = _make_observation_posterior()

        result = analyze_dimensionality(posterior)

        assert result.group_layout == posterior.group_layout

    def test_records_analysis_provenance(self) -> None:
        """Results retain the method and thresholds that produced them."""
        result = analyze_dimensionality(
            _make_observation_posterior(),
            method="posterior_mean",
            shared_variance_threshold=0.35,
            signal_to_noise_ratio_threshold=0.5,
        )

        assert result.method == "posterior_mean"
        assert result.shared_variance_threshold == 0.35
        assert result.signal_to_noise_ratio_threshold == 0.5

    def test_analysis_returns_typed_result_with_consistent_shapes(self) -> None:
        """Result fields align across groups, latents, and observed types."""
        result = analyze_dimensionality(_make_observation_posterior())

        assert isinstance(result, DimensionalityResult)
        assert result.shared_variance.shape == (2, 2)
        assert result.shared_variance_fraction.shape == (2, 2)
        assert result.signal_to_noise_ratio.shape == (2,)
        assert result.significant_latent_mask.shape == (2, 2)
        assert result.dimension_types.shape[1] == 2
        assert result.counts.shape == (result.dimension_types.shape[0],)
        assert result.shared_variance_fraction_by_type.shape == (
            result.dimension_types.shape[0],
            2,
        )

    def test_rejects_invalid_group_layout_type(self) -> None:
        """The result requires typed observation-group metadata."""
        result = analyze_dimensionality(_make_observation_posterior())

        with pytest.raises(TypeError, match="GroupLayout"):
            replace(result, group_layout=object())

    def test_rejects_group_layout_with_incompatible_group_count(self) -> None:
        """The layout and group-indexed tensors describe the same groups."""
        result = analyze_dimensionality(_make_observation_posterior())

        with pytest.raises(ValueError, match="group dimension"):
            replace(result, group_layout=GroupLayout((1, 1, 1)))


class TestAnalyzePairwiseDimensionality:
    """Tests for pairwise summaries of groupwise dimensionality analyses."""

    def test_returns_all_pairs_in_lexicographic_order(self) -> None:
        """The result covers each unique pair in a predictable order."""
        dimensionality = _make_dimensionality_result()

        result = analyze_pairwise_dimensionality(dimensionality)

        assert isinstance(result, PairwiseDimensionalityResult)
        expected_pairs = torch.tensor([[0, 1], [0, 2], [1, 2]])
        assert torch.equal(result.pairs, expected_pairs)

    def test_counts_nonexclusive_overlap(self) -> None:
        """Latents shared by three groups contribute to all three pairs."""
        result = analyze_pairwise_dimensionality(_make_dimensionality_result())

        # The first latent is shared by every group. Each pair also has one
        # additional pair-specific latent, giving two dimensions per pair.
        assert torch.equal(result.group_dimensionality, torch.tensor([4, 3, 3]))
        assert torch.equal(result.shared_dimensionality, torch.tensor([2, 2, 2]))

    def test_sums_each_groups_fraction_over_shared_latents(self) -> None:
        """Pair summaries retain each group's variance normalization."""
        result = analyze_pairwise_dimensionality(_make_dimensionality_result())

        expected = torch.tensor(
            [[0.3, 0.5], [0.4, 0.6], [0.7, 0.65]],
            dtype=torch.float64,
        )
        torch.testing.assert_close(result.shared_variance_fraction, expected)

    def test_preserves_analysis_provenance(self) -> None:
        """Pairwise results identify the source layout and analysis choices."""
        dimensionality = _make_dimensionality_result()

        result = analyze_pairwise_dimensionality(dimensionality)

        assert result.group_layout == dimensionality.group_layout
        assert result.method == dimensionality.method
        assert (
            result.shared_variance_threshold == dimensionality.shared_variance_threshold
        )
        assert (
            result.signal_to_noise_ratio_threshold
            == dimensionality.signal_to_noise_ratio_threshold
        )

    def test_continuous_statistics_preserve_autograd(self) -> None:
        """Pairwise variance fractions remain connected to their inputs."""
        fraction = torch.tensor(
            [
                [0.1, 0.2, 0.3, 0.0, 0.4],
                [0.2, 0.3, 0.0, 0.5, 0.0],
                [0.25, 0.0, 0.35, 0.4, 0.0],
            ],
            dtype=torch.float64,
            requires_grad=True,
        )
        dimensionality = _make_dimensionality_result(
            shared_variance_fraction=fraction,
        )

        result = analyze_pairwise_dimensionality(dimensionality)
        gradient = torch.autograd.grad(
            result.shared_variance_fraction.square().sum(),
            fraction,
        )[0]

        assert torch.isfinite(gradient).all()
        assert torch.count_nonzero(gradient) > 0

    def test_rejects_non_result_input(self) -> None:
        """Pairwise analysis requires a completed dimensionality result."""
        with pytest.raises(TypeError, match="DimensionalityResult"):
            analyze_pairwise_dimensionality(object())  # type: ignore[arg-type]

    def test_rejects_single_group_analysis(self) -> None:
        """Pairwise analysis requires at least two observation groups."""
        dimensionality = analyze_dimensionality(
            _make_observation_posterior(),
        )
        dimensionality = replace(
            dimensionality,
            group_layout=GroupLayout((3,)),
            shared_variance=dimensionality.shared_variance[:1],
            shared_variance_fraction=dimensionality.shared_variance_fraction[:1],
            signal_to_noise_ratio=dimensionality.signal_to_noise_ratio[:1],
            significant_latent_mask=dimensionality.significant_latent_mask[:1],
            dimension_types=dimensionality.dimension_types[:, :1],
            shared_variance_fraction_by_type=(
                dimensionality.shared_variance_fraction_by_type[:, :1]
            ),
        )

        with pytest.raises(ValueError, match="at least two groups"):
            analyze_pairwise_dimensionality(dimensionality)


class TestPairwiseDimensionalityResult:
    """Tests for the typed pairwise-dimensionality result."""

    @pytest.mark.parametrize(
        ("field", "value", "message"),
        [
            ("pairs", torch.ones(3, 2, dtype=torch.int32), "torch.int64"),
            ("shared_dimensionality", torch.ones(2, dtype=torch.int64), "n_pairs"),
            (
                "shared_variance_fraction",
                torch.ones(3, 3),
                "n_pairs, 2",
            ),
        ],
    )
    def test_rejects_incompatible_schema(
        self,
        field: str,
        value: torch.Tensor,
        message: str,
    ) -> None:
        """Result tensors must follow their documented dtypes and shapes."""
        result = analyze_pairwise_dimensionality(_make_dimensionality_result())

        with pytest.raises((TypeError, ValueError), match=message):
            replace(result, **{field: value})


class TestSignificantLatentMask:
    """Tests for groupwise latent-variable significance classification."""

    def test_includes_values_equal_to_threshold(self) -> None:
        """The shared-variance threshold is inclusive."""
        fraction = torch.tensor(
            [[0.02, 0.019, 0.961], [0.0, 0.5, 0.5]],
        )
        expected = torch.tensor(
            [[True, False, True], [False, True, True]],
        )

        result = significant_latent_mask(fraction, threshold=0.02)

        assert torch.equal(result, expected)

    @pytest.mark.parametrize(
        "value",
        [object(), torch.ones(1, 2, dtype=torch.int64)],
    )
    def test_requires_floating_point_tensor(self, value: object) -> None:
        """Shared-variance fractions must be a floating-point tensor."""
        with pytest.raises(TypeError, match=r"floating-point|torch.Tensor"):
            significant_latent_mask(value)  # type: ignore[arg-type]

    @pytest.mark.parametrize(
        "value",
        [torch.tensor([1.0, 2.0]), torch.empty(0, 2)],
    )
    def test_requires_nonempty_matrix(self, value: torch.Tensor) -> None:
        """Shared-variance fractions must contain group and latent dimensions."""
        with pytest.raises(ValueError, match="n_groups, latent_dim"):
            significant_latent_mask(value)

    @pytest.mark.parametrize("threshold", [0.0, -0.1, 1.1, float("inf")])
    def test_significance_rejects_invalid_threshold(self, threshold: float) -> None:
        """Significance thresholds must be finite fractions above zero."""
        with pytest.raises(ValueError, match="interval"):
            significant_latent_mask(torch.ones(1, 1), threshold=threshold)

    def test_significance_rejects_integer_threshold(self) -> None:
        """Threshold validation matches the float-only type annotation."""
        with pytest.raises(TypeError, match="must be a float"):
            significant_latent_mask(torch.ones(1, 1), threshold=1)  # type: ignore[arg-type]
