"""Test Group Factor Analysis model compaction."""

from dataclasses import replace

import pytest
import torch

from latents.data import GroupLayout
from latents.distributions import DiagonalGaussianPosterior, GammaPosterior
from latents.gfa import GFAModel
from latents.gfa.analysis import DimensionalityResult, analyze_dimensionality
from latents.observation.gaussian import (
    BayesianGaussianObservationPosterior,
    BayesianGaussianObservationPrior,
    GaussianLoadingPosterior,
)


def _make_fitted_model(
    *,
    dtype: torch.dtype = torch.float64,
    disconnected_middle: bool = False,
) -> GFAModel:
    """Construct a fitted three-dimensional model with two relevant dimensions."""
    group_layout = GroupLayout((2, 1))
    if disconnected_middle:
        loading_mask = torch.tensor([[True, False, True], [True, False, True]])
    else:
        loading_mask = torch.tensor([[True, True, True], [True, False, True]])

    prior = BayesianGaussianObservationPrior.structured(
        group_layout,
        ard_shape=torch.full((2, 3), 1.5, dtype=dtype),
        ard_rate=torch.full((2, 3), 2.0, dtype=dtype),
        offset_precision=torch.tensor([2.0, 3.0, 4.0], dtype=dtype),
        noise_precision_shape=torch.tensor([3.0, 4.0, 5.0], dtype=dtype),
        noise_precision_rate=torch.tensor([1.0, 1.5, 2.0], dtype=dtype),
        loading_mask=loading_mask,
    )

    loading_mean = torch.tensor(
        [[3.0, 0.1, 0.1], [3.0, 0.1, 0.1], [0.1, 0.1, 3.0]],
        dtype=dtype,
    )
    loading_covariance_factor = torch.tensor(
        [
            [[1.0, 0.0, 0.0], [0.2, 2.0, 0.0], [0.3, 0.4, 3.0]],
            [[1.1, 0.0, 0.0], [0.1, 1.5, 0.0], [0.2, 0.5, 2.5]],
            [[1.2, 0.0, 0.0], [0.0, 0.0, 0.0], [0.4, 0.0, 2.2]],
        ],
        dtype=dtype,
    )
    if disconnected_middle:
        # Remove the middle coordinate from both covariance axes so it has no
        # influence on latent inference in the uncompressed model.
        loading_covariance_factor[:, 1, :] = 0
        loading_covariance_factor[:, :, 1] = 0

    posterior = BayesianGaussianObservationPosterior(
        loading=GaussianLoadingPosterior(
            group_layout=group_layout,
            mean=loading_mean,
            covariance_factor=loading_covariance_factor,
            loading_mask=loading_mask,
        ),
        ard=GammaPosterior(
            shape=torch.full((2, 3), 4.0, dtype=dtype),
            rate=torch.full((2, 3), 2.0, dtype=dtype),
        ),
        offset=DiagonalGaussianPosterior(
            mean=torch.tensor([0.2, -0.3, 0.4], dtype=dtype),
            std=torch.tensor([0.1, 0.2, 0.3], dtype=dtype),
        ),
        noise_precision=GammaPosterior(
            shape=torch.tensor([5.0, 6.0, 7.0], dtype=dtype),
            rate=torch.tensor([2.0, 2.5, 3.0], dtype=dtype),
        ),
    )
    model = GFAModel.from_prior(prior)
    model._set_observation_posterior(posterior)
    return model


def _analyze_model(model: GFAModel) -> DimensionalityResult:
    """Identify the two intentionally relevant latent variables."""
    return analyze_dimensionality(
        model.observation_posterior,
        shared_variance_threshold=0.2,
        signal_to_noise_ratio_threshold=0.0,
        method="posterior_mean",
    )


class TestGFAModelCompaction:
    """Tests for constructing smaller fitted models after analysis."""

    def test_retains_latents_significant_in_any_group(self) -> None:
        """Compaction uses the union of groupwise significance decisions."""
        model = _make_fitted_model()
        dimensionality = _analyze_model(model)
        expected_significance = torch.tensor(
            [[True, False, False], [False, False, True]]
        )

        compacted = model.compact(dimensionality=dimensionality)

        assert torch.equal(
            dimensionality.significant_latent_mask,
            expected_significance,
        )
        assert model.latent_dim == 3
        assert compacted.latent_dim == 2
        assert compacted.is_fitted

    def test_preserves_retained_parameters_and_structural_mask(self) -> None:
        """Retained dimensions keep their prior, posterior, and topology values."""
        model = _make_fitted_model()
        compacted = model.compact(dimensionality=_analyze_model(model))
        retained = torch.tensor([0, 2])
        source_prior = model.prior
        compacted_prior = compacted.prior
        source_posterior = model.observation_posterior
        compacted_posterior = compacted.observation_posterior

        parameter_pairs = (
            (compacted_prior.ard_shape, source_prior.ard_shape[:, retained]),
            (compacted_prior.ard_rate, source_prior.ard_rate[:, retained]),
            (compacted_prior.offset_precision, source_prior.offset_precision),
            (
                compacted_prior.noise_precision_shape,
                source_prior.noise_precision_shape,
            ),
            (
                compacted_prior.noise_precision_rate,
                source_prior.noise_precision_rate,
            ),
            (
                compacted_posterior.loading.mean,
                source_posterior.loading.mean[:, retained],
            ),
            (compacted_posterior.ard.shape, source_posterior.ard.shape[:, retained]),
            (compacted_posterior.ard.rate, source_posterior.ard.rate[:, retained]),
            (compacted_posterior.offset.mean, source_posterior.offset.mean),
            (compacted_posterior.offset.std, source_posterior.offset.std),
            (
                compacted_posterior.noise_precision.shape,
                source_posterior.noise_precision.shape,
            ),
            (
                compacted_posterior.noise_precision.rate,
                source_posterior.noise_precision.rate,
            ),
        )
        for actual, expected in parameter_pairs:
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)

        assert torch.equal(
            compacted_prior.loading_mask,
            source_prior.loading_mask[:, retained],
        )
        assert torch.equal(
            compacted_posterior.loading.loading_mask,
            source_posterior.loading.loading_mask[:, retained],
        )
        assert torch.all(compacted_prior.loading_mask)

    @pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
    def test_marginalizes_loading_covariance_before_refactorization(
        self,
        dtype: torch.dtype,
    ) -> None:
        """The compact factor represents the retained covariance submatrix."""
        model = _make_fitted_model(dtype=dtype)
        compacted = model.compact(dimensionality=_analyze_model(model))
        retained = torch.tensor([0, 2])
        source_loading = model.observation_posterior.loading
        expected_covariance = source_loading.covariance.index_select(
            -2, retained
        ).index_select(-1, retained)

        torch.testing.assert_close(
            compacted.observation_posterior.loading.covariance,
            expected_covariance,
        )

        # Directly slicing a Cholesky factor would discard variance contributed
        # through the removed middle coordinate in the first two loading rows.
        sliced_factor = source_loading.covariance_factor.index_select(
            -2, retained
        ).index_select(-1, retained)
        sliced_covariance = sliced_factor @ sliced_factor.mT
        assert not torch.allclose(sliced_covariance, expected_covariance)

    def test_returns_independent_model_without_mutating_source(self) -> None:
        """Compaction leaves the fitted source model and its buffers unchanged."""
        model = _make_fitted_model()
        original_loading = model.observation_posterior.loading.mean.clone()

        compacted = model.compact(dimensionality=_analyze_model(model))

        torch.testing.assert_close(
            model.observation_posterior.loading.mean,
            original_loading,
            rtol=0,
            atol=0,
        )
        assert model.latent_dim == 3
        assert compacted.prior.ard_shape.data_ptr() != model.prior.ard_shape.data_ptr()

    def test_preserves_retained_inference_for_disconnected_dimension(self) -> None:
        """Removing a disconnected dimension leaves retained posterior means intact."""
        model = _make_fitted_model(disconnected_middle=True)
        compacted = model.compact(dimensionality=_analyze_model(model))
        observations = torch.tensor(
            [[1.0, -0.5, 0.2], [0.3, 0.8, -0.4], [-0.2, 0.4, 1.1]],
            dtype=torch.float64,
        )

        torch.testing.assert_close(
            compacted(observations),
            model(observations)[:, [0, 2]],
        )

    def test_rejects_unfitted_model(self) -> None:
        """Compaction requires fitted observation-model parameters."""
        fitted = _make_fitted_model()
        unfitted = GFAModel.from_prior(fitted.prior)

        with pytest.raises(RuntimeError, match="fitted before compaction"):
            unfitted.compact(dimensionality=_analyze_model(fitted))

    def test_rejects_invalid_analysis_type(self) -> None:
        """Compaction requires a typed dimensionality-analysis result."""
        with pytest.raises(TypeError, match="DimensionalityResult"):
            _make_fitted_model().compact(dimensionality=object())  # type: ignore[arg-type]

    def test_rejects_incompatible_analysis(self) -> None:
        """Compaction requires analysis with matching dimensions and dtype."""
        model = _make_fitted_model()
        dimensionality = _analyze_model(model)
        compacted = model.compact(dimensionality=dimensionality)

        with pytest.raises(ValueError, match="group and latent dimensions"):
            model.compact(dimensionality=_analyze_model(compacted))

        float32_dimensionality = _analyze_model(_make_fitted_model(dtype=torch.float32))
        with pytest.raises(ValueError, match="identical dtypes"):
            model.compact(dimensionality=float32_dimensionality)

    def test_rejects_analysis_from_different_group_layout(self) -> None:
        """Equal group counts do not make different group boundaries compatible."""
        model = _make_fitted_model()
        dimensionality = _analyze_model(model)
        dimensionality = replace(
            dimensionality,
            group_layout=GroupLayout((1, 2)),
        )

        with pytest.raises(ValueError, match="identical group layouts"):
            model.compact(dimensionality=dimensionality)

    def test_rejects_zero_dimensional_result(self) -> None:
        """Noise-only model construction remains outside compaction's contract."""
        model = _make_fitted_model()
        initial = _analyze_model(model)
        threshold = float(initial.signal_to_noise_ratio.max()) + 1.0
        dimensionality = analyze_dimensionality(
            model.observation_posterior,
            shared_variance_threshold=0.2,
            signal_to_noise_ratio_threshold=threshold,
            method="posterior_mean",
        )

        assert not torch.any(dimensionality.significant_latent_mask)
        with pytest.raises(ValueError, match="at least one significant"):
            model.compact(dimensionality=dimensionality)
