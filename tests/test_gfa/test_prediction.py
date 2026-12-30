"""Test group factor analysis (GFA) prediction utilities."""

import pytest
import torch

from latents.data import GroupLayout
from latents.distributions import DiagonalGaussianPosterior, GammaPosterior
from latents.gfa.prediction import (
    PredictionMetrics,
    leave_group_out_predictive_performance,
    predict_group,
    predict_leave_group_out,
    prediction_metrics,
)
from latents.gfa.functional import infer_latent_posterior
from latents.observation.gaussian import (
    BayesianGaussianObservationPosterior,
    GaussianLoadingPosterior,
)


def _make_observation_posterior(
    *,
    dtype: torch.dtype = torch.float64,
) -> BayesianGaussianObservationPosterior:
    """Construct a nontrivial posterior for prediction tests."""
    group_layout = GroupLayout((3, 2))
    return BayesianGaussianObservationPosterior(
        loading=GaussianLoadingPosterior(
            group_layout=group_layout,
            mean=torch.tensor(
                [
                    [0.8, -0.2],
                    [0.1, 0.5],
                    [-0.4, 0.3],
                    [0.6, 0.2],
                    [-0.1, 0.7],
                ],
                dtype=dtype,
            ),
            covariance_factor=torch.tensor(
                [
                    [[0.30, 0.00], [0.05, 0.25]],
                    [[0.25, 0.00], [-0.02, 0.20]],
                    [[0.20, 0.00], [0.04, 0.35]],
                    [[0.15, 0.00], [0.01, 0.30]],
                    [[0.28, 0.00], [-0.03, 0.22]],
                ],
                dtype=dtype,
            ),
            loading_mask=torch.ones(2, 2, dtype=torch.bool),
        ),
        ard=GammaPosterior(
            shape=torch.full((2, 2), 2.0, dtype=dtype),
            rate=torch.ones(2, 2, dtype=dtype),
        ),
        offset=DiagonalGaussianPosterior(
            mean=torch.tensor([0.2, -0.1, 0.3, 0.0, -0.2], dtype=dtype),
            std=torch.full((5,), 0.1, dtype=dtype),
        ),
        noise_precision=GammaPosterior(
            shape=torch.tensor([3.0, 4.0, 5.0, 6.0, 7.0], dtype=dtype),
            rate=torch.tensor([1.5, 2.5, 2.0, 3.0, 3.5], dtype=dtype),
        ),
    )


def _make_observations(*, dtype: torch.dtype = torch.float64) -> torch.Tensor:
    """Construct feature-last observations for prediction tests."""
    return torch.tensor(
        [
            [1.0, -0.5, 0.2, 0.7, -1.0],
            [0.3, 0.8, -0.4, 1.2, 0.1],
            [-0.2, 0.4, 1.1, -0.6, 0.5],
        ],
        dtype=dtype,
    )


class TestPredictGroup:
    """Tests for single-target group prediction."""

    def test_matches_independent_conditional_mean(self) -> None:
        """Prediction agrees with a direct conditional Gaussian calculation."""
        posterior = _make_observation_posterior()
        observations = _make_observations()
        prediction_group_layout = GroupLayout((2, 1, 2))
        source_groups = (0, 2)
        source_indices = torch.tensor([0, 1, 3, 4])
        target_index = 2

        source_loading_mean = posterior.loading.mean.index_select(0, source_indices)
        source_loading_second_moment = posterior.loading.second_moment.index_select(
            0, source_indices
        )
        source_offset_mean = posterior.offset.mean.index_select(0, source_indices)
        source_noise_precision = posterior.noise_precision.mean.index_select(
            0, source_indices
        )
        source_observations = observations.index_select(1, source_indices)

        # The analysis groups (2, 1, 2) cut across the posterior's structural
        # groups (3, 2), but both layouts describe the same observation axis.
        latent_precision = torch.eye(2, dtype=torch.float64) + torch.einsum(
            "d,dij->ij",
            source_noise_precision,
            source_loading_second_moment,
        )
        latent_covariance = torch.linalg.inv(latent_precision)
        latent_mean = (
            ((source_observations - source_offset_mean) * source_noise_precision)
            @ source_loading_mean
            @ latent_covariance
        )
        expected = (
            latent_mean @ posterior.loading.mean[target_index].unsqueeze(-1)
            + posterior.offset.mean[target_index]
        )

        actual = predict_group(
            (observations[:, :2], observations[:, 3:]),
            posterior,
            prediction_group_layout=prediction_group_layout,
            source_groups=source_groups,
            target_group=1,
        )

        assert actual.shape == (3, 1)
        torch.testing.assert_close(actual, expected)

    def test_allows_groups_unused_by_one_prediction(self) -> None:
        """Source groups need not include every available nontarget group."""
        posterior = _make_observation_posterior()
        observations = _make_observations()
        prediction_group_layout = GroupLayout((2, 1, 2))
        latent_posterior = infer_latent_posterior(
            observations[:, :2],
            posterior,
            observation_indices=(0, 1),
        )
        expected = (
            latent_posterior.mean @ posterior.loading.mean[3:].mT
            + posterior.offset.mean[3:]
        )

        actual = predict_group(
            (observations[:, :2],),
            posterior,
            prediction_group_layout=prediction_group_layout,
            source_groups=(0,),
            target_group=2,
        )

        torch.testing.assert_close(actual, expected)

    @pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
    def test_preserves_dtype_and_device(self, dtype: torch.dtype) -> None:
        """Prediction preserves the source observation dtype and device."""
        observations = _make_observations(dtype=dtype)

        prediction = predict_group(
            (observations[:, :2], observations[:, 3:]),
            _make_observation_posterior(dtype=dtype),
            prediction_group_layout=GroupLayout((2, 1, 2)),
            source_groups=(0, 2),
            target_group=1,
        )

        assert prediction.dtype == dtype
        assert prediction.device.type == "cpu"

    def test_preserves_autograd_paths(self) -> None:
        """Prediction remains differentiable through data and posterior tensors."""
        observations = _make_observations().requires_grad_()
        posterior = _make_observation_posterior()
        posterior.loading.mean.requires_grad_()
        posterior.loading.covariance_factor.requires_grad_()
        posterior.offset.mean.requires_grad_()
        posterior.noise_precision.shape.requires_grad_()
        posterior.noise_precision.rate.requires_grad_()

        prediction = predict_group(
            (observations[:, :2], observations[:, 3:]),
            posterior,
            prediction_group_layout=GroupLayout((2, 1, 2)),
            source_groups=(0, 2),
            target_group=1,
        )
        gradients = torch.autograd.grad(
            prediction.square().sum(),
            (
                observations,
                posterior.loading.mean,
                posterior.loading.covariance_factor,
                posterior.offset.mean,
                posterior.noise_precision.shape,
                posterior.noise_precision.rate,
            ),
        )

        for gradient in gradients:
            assert torch.isfinite(gradient).all()
            assert torch.count_nonzero(gradient) > 0


class TestPredictGroupValidation:
    """Tests for single-target group prediction validation."""

    @pytest.mark.parametrize(
        ("name", "value", "match"),
        [
            ("source_group_observations", [], "must be a tuple"),
            ("observation_posterior", object(), "observation_posterior"),
            ("prediction_group_layout", object(), "prediction_group_layout"),
            ("source_groups", [0], "source_groups must be a tuple"),
            ("target_group", True, "target_group must be an integer"),
        ],
    )
    def test_rejects_invalid_input_types(
        self,
        name: str,
        value: object,
        match: str,
    ) -> None:
        """Top-level inputs must have their prescribed types."""
        arguments = {
            "source_group_observations": (_make_observations()[:, :2],),
            "observation_posterior": _make_observation_posterior(),
            "prediction_group_layout": GroupLayout((2, 1, 2)),
            "source_groups": (0,),
            "target_group": 2,
        }
        arguments[name] = value

        with pytest.raises(TypeError, match=match):
            predict_group(**arguments)  # type: ignore[arg-type]

    @pytest.mark.parametrize(
        ("source_groups", "target_group", "match"),
        [
            ((), 1, "at least one"),
            ((0, 1.0), 2, "only integers"),
            ((2, 0), 1, "strictly increasing"),
            ((0, 0), 1, "strictly increasing"),
            ((-1,), 1, "within prediction_group_layout"),
            ((3,), 1, "within prediction_group_layout"),
            ((0,), -1, "target_group must lie within"),
            ((0,), 3, "target_group must lie within"),
            ((0, 2), 2, "must not also be a source"),
        ],
    )
    def test_rejects_invalid_group_selection(
        self,
        source_groups: tuple[int, ...],
        target_group: int,
        match: str,
    ) -> None:
        """Source and target indices must define distinct valid groups."""
        source_observations = tuple(
            torch.ones(3, 1, dtype=torch.float64) for _ in source_groups
        )

        with pytest.raises((TypeError, ValueError), match=match):
            predict_group(
                source_observations,
                _make_observation_posterior(),
                prediction_group_layout=GroupLayout((1, 2, 2)),
                source_groups=source_groups,
                target_group=target_group,
            )

    def test_rejects_layout_not_spanning_posterior(self) -> None:
        """The prediction group layout must span the fitted observation space."""
        with pytest.raises(ValueError, match="span the fitted observation space"):
            predict_group(
                (torch.ones(3, 2, dtype=torch.float64),),
                _make_observation_posterior(),
                prediction_group_layout=GroupLayout((2, 2)),
                source_groups=(0,),
                target_group=1,
            )

    def test_rejects_mismatched_source_count(self) -> None:
        """Each selected source group must have one observation tensor."""
        with pytest.raises(ValueError, match="same number of groups"):
            predict_group(
                (torch.ones(3, 2, dtype=torch.float64),),
                _make_observation_posterior(),
                prediction_group_layout=GroupLayout((2, 1, 2)),
                source_groups=(0, 2),
                target_group=1,
            )

    @pytest.mark.parametrize(
        ("source_group_observations", "match"),
        [
            ((object(),), "contain only tensors"),
            ((torch.ones(3, 2, dtype=torch.int64),), "floating-point"),
            ((torch.ones(2),), "must have shape"),
            ((torch.ones(0, 2),), "at least one sample"),
            ((torch.ones(3, 1),), "dimension must match"),
        ],
    )
    def test_rejects_invalid_source_tensor(
        self,
        source_group_observations: tuple[object, ...],
        match: str,
    ) -> None:
        """Each source tensor must satisfy the selected group's contract."""
        with pytest.raises((TypeError, ValueError), match=match):
            predict_group(
                source_group_observations,  # type: ignore[arg-type]
                _make_observation_posterior(),
                prediction_group_layout=GroupLayout((2, 1, 2)),
                source_groups=(0,),
                target_group=1,
            )

    @pytest.mark.parametrize(
        ("second_source", "match"),
        [
            (torch.ones(2, 2, dtype=torch.float64), "same n_samples"),
            (torch.ones(3, 2, dtype=torch.float32), "identical dtypes"),
            (torch.ones(3, 2, dtype=torch.float64, device="meta"), "same device"),
        ],
    )
    def test_rejects_incompatible_source_tensors(
        self,
        second_source: torch.Tensor,
        match: str,
    ) -> None:
        """All source tensors must share sample count, dtype, and device."""
        with pytest.raises(ValueError, match=match):
            predict_group(
                (
                    torch.ones(3, 2, dtype=torch.float64),
                    second_source,
                ),
                _make_observation_posterior(),
                prediction_group_layout=GroupLayout((2, 1, 2)),
                source_groups=(0, 2),
                target_group=1,
            )


class TestPredictLeaveGroupOut:
    """Tests for leave-group-out prediction."""

    def test_matches_explicit_single_group_predictions(self) -> None:
        """The wrapper assembles one prediction from each held-out group."""
        observations = _make_observations()
        posterior = _make_observation_posterior()
        prediction_group_layout = GroupLayout((2, 1, 2))
        group_observations = prediction_group_layout.split(observations)
        expected_groups = []
        for target_group in range(prediction_group_layout.n_groups):
            source_groups = tuple(
                group
                for group in range(prediction_group_layout.n_groups)
                if group != target_group
            )
            expected_groups.append(
                predict_group(
                    tuple(group_observations[group] for group in source_groups),
                    posterior,
                    prediction_group_layout=prediction_group_layout,
                    source_groups=source_groups,
                    target_group=target_group,
                )
            )
        expected = torch.cat(expected_groups, dim=-1)

        actual = predict_leave_group_out(
            observations,
            posterior,
            prediction_group_layout=prediction_group_layout,
        )

        assert actual.shape == observations.shape
        torch.testing.assert_close(actual, expected)

    def test_target_prediction_does_not_use_target_observations(self) -> None:
        """A held-out group's data cannot leak into its own prediction."""
        observations = _make_observations()
        posterior = _make_observation_posterior()
        prediction_group_layout = GroupLayout((2, 1, 2))
        target_slice = prediction_group_layout.slices[1]
        changed_observations = observations.clone()
        changed_observations[:, target_slice] += 100.0

        baseline = predict_leave_group_out(
            observations,
            posterior,
            prediction_group_layout=prediction_group_layout,
        )
        changed = predict_leave_group_out(
            changed_observations,
            posterior,
            prediction_group_layout=prediction_group_layout,
        )

        torch.testing.assert_close(
            changed[:, target_slice],
            baseline[:, target_slice],
        )

    @pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
    def test_preserves_dtype_and_device(self, dtype: torch.dtype) -> None:
        """Predictions preserve the observation dtype and device."""
        predictions = predict_leave_group_out(
            _make_observations(dtype=dtype),
            _make_observation_posterior(dtype=dtype),
            prediction_group_layout=GroupLayout((2, 1, 2)),
        )

        assert predictions.dtype == dtype
        assert predictions.device.type == "cpu"

    def test_preserves_autograd_paths(self) -> None:
        """All held-out predictions remain connected to their source data."""
        observations = _make_observations().requires_grad_()

        predictions = predict_leave_group_out(
            observations,
            _make_observation_posterior(),
            prediction_group_layout=GroupLayout((2, 1, 2)),
        )
        gradient = torch.autograd.grad(predictions.square().sum(), observations)[0]

        assert torch.isfinite(gradient).all()
        assert torch.count_nonzero(gradient) > 0


class TestPredictLeaveGroupOutValidation:
    """Tests for leave-group-out prediction validation."""

    @pytest.mark.parametrize(
        ("name", "value", "match"),
        [
            ("observations", object(), "observations must be a torch.Tensor"),
            (
                "observations",
                torch.ones(3, 5, dtype=torch.int64),
                "floating-point",
            ),
            ("observation_posterior", object(), "observation_posterior"),
            ("prediction_group_layout", object(), "prediction_group_layout"),
        ],
    )
    def test_rejects_invalid_input_types(
        self,
        name: str,
        value: object,
        match: str,
    ) -> None:
        """Top-level inputs must have their prescribed types."""
        arguments = {
            "observations": _make_observations(),
            "observation_posterior": _make_observation_posterior(),
            "prediction_group_layout": GroupLayout((2, 1, 2)),
        }
        arguments[name] = value

        with pytest.raises(TypeError, match=match):
            predict_leave_group_out(**arguments)  # type: ignore[arg-type]

    @pytest.mark.parametrize(
        ("observations", "match"),
        [
            (torch.ones(5, dtype=torch.float64), "must have shape"),
            (torch.ones(2, 3, 5, dtype=torch.float64), "must have shape"),
            (torch.ones(0, 5, dtype=torch.float64), "at least one sample"),
            (torch.ones(3, 4, dtype=torch.float64), "final dimension"),
        ],
    )
    def test_rejects_incompatible_observation_shape(
        self,
        observations: torch.Tensor,
        match: str,
    ) -> None:
        """Complete observations must match the feature-last group layout."""
        with pytest.raises(ValueError, match=match):
            predict_leave_group_out(
                observations,
                _make_observation_posterior(),
                prediction_group_layout=GroupLayout((2, 1, 2)),
            )

    def test_rejects_single_group_layout(self) -> None:
        """Leave-group-out prediction requires a nonempty source set."""
        with pytest.raises(ValueError, match="at least two groups"):
            predict_leave_group_out(
                _make_observations(),
                _make_observation_posterior(),
                prediction_group_layout=GroupLayout((5,)),
            )

    def test_rejects_layout_not_spanning_posterior(self) -> None:
        """The prediction group layout must span the fitted observation space."""
        with pytest.raises(ValueError, match="span the fitted observation space"):
            predict_leave_group_out(
                torch.ones(3, 4, dtype=torch.float64),
                _make_observation_posterior(),
                prediction_group_layout=GroupLayout((2, 2)),
            )


class TestPredictionMetricsResult:
    """Tests for the typed prediction-metric result."""

    def test_preserves_scalar_metrics(self) -> None:
        """Construction retains both scalar tensor fields."""
        r2 = torch.tensor(0.5, dtype=torch.float64)
        mean_squared_error = torch.tensor(0.25, dtype=torch.float64)

        result = PredictionMetrics(
            r2=r2,
            mean_squared_error=mean_squared_error,
        )

        assert result.r2 is r2
        assert result.mean_squared_error is mean_squared_error

    @pytest.mark.parametrize(
        ("name", "value", "match"),
        [
            ("r2", object(), "r2 must be a torch.Tensor"),
            (
                "mean_squared_error",
                torch.tensor(1, dtype=torch.int64),
                "floating-point",
            ),
        ],
    )
    def test_rejects_invalid_field_types(
        self,
        name: str,
        value: object,
        match: str,
    ) -> None:
        """Metric fields must be floating-point tensors."""
        arguments = {
            "r2": torch.tensor(0.5),
            "mean_squared_error": torch.tensor(0.25),
        }
        arguments[name] = value

        with pytest.raises(TypeError, match=match):
            PredictionMetrics(**arguments)  # type: ignore[arg-type]

    @pytest.mark.parametrize("name", ["r2", "mean_squared_error"])
    def test_rejects_nonscalar_fields(self, name: str) -> None:
        """Each aggregate metric must be scalar."""
        arguments = {
            "r2": torch.tensor(0.5),
            "mean_squared_error": torch.tensor(0.25),
        }
        arguments[name] = torch.ones(1)

        with pytest.raises(ValueError, match=f"{name} must be scalar"):
            PredictionMetrics(**arguments)

    def test_rejects_mismatched_dtype(self) -> None:
        """Both metric fields must share one dtype."""
        with pytest.raises(ValueError, match="identical dtypes"):
            PredictionMetrics(
                r2=torch.tensor(0.5, dtype=torch.float32),
                mean_squared_error=torch.tensor(0.25, dtype=torch.float64),
            )

    def test_rejects_mismatched_device(self) -> None:
        """Both metric fields must reside on one device."""
        with pytest.raises(ValueError, match="same device"):
            PredictionMetrics(
                r2=torch.tensor(0.5),
                mean_squared_error=torch.tensor(0.25, device="meta"),
            )


class TestPredictionMetrics:
    """Tests for aggregate prediction metrics."""

    def test_matches_independent_aggregate_calculation(self) -> None:
        """Metrics use per-dimension centering and pooled squared errors."""
        observations = torch.tensor(
            [[0.0, 10.0], [2.0, 10.0], [4.0, 10.0]],
            dtype=torch.float64,
        )
        predictions = torch.tensor(
            [[0.0, 9.0], [1.0, 11.0], [5.0, 10.0]],
            dtype=torch.float64,
        )

        result = prediction_metrics(observations, predictions)

        # The pooled squared error is 4. The first dimension has centered
        # squared variation 8, while the constant second dimension contributes 0.
        torch.testing.assert_close(result.r2, torch.tensor(0.5, dtype=torch.float64))
        torch.testing.assert_close(
            result.mean_squared_error,
            torch.tensor(2.0 / 3.0, dtype=torch.float64),
        )

    def test_preserves_negative_r2(self) -> None:
        """Predictions worse than the observed mean retain a negative R-squared."""
        observations = torch.tensor([[0.0], [1.0], [2.0]])
        predictions = observations + 10.0

        result = prediction_metrics(observations, predictions)

        assert result.r2 < 0

    @pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
    def test_r2_preserves_small_variation_at_large_offsets(
        self, dtype: torch.dtype
    ) -> None:
        """R-squared is accurate even when the exact mean is unrepresentable."""
        # At this magnitude, consecutive integers are representable, but
        # their midpoint is not. The two observations still differ by one.
        offset = 1.0 / torch.finfo(dtype).eps
        observations = torch.tensor([[offset], [offset + 1.0]], dtype=dtype)
        predictions = torch.full_like(observations, offset)

        result = prediction_metrics(observations, predictions)

        # Squared error is 1 and total variation is 0.5, giving 1 - 1 / 0.5.
        torch.testing.assert_close(result.r2, torch.tensor(-1.0, dtype=dtype))

    def test_constant_observations_return_undefined_r2(self) -> None:
        """Zero observed variation produces the natural undefined result."""
        # Averaging three copies of 0.1 can introduce a small rounding error.
        observations = torch.full((3, 2), 0.1, dtype=torch.float64)

        result = prediction_metrics(observations, observations)

        assert torch.isnan(result.r2)
        torch.testing.assert_close(
            result.mean_squared_error, torch.tensor(0.0, dtype=torch.float64)
        )

    @pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
    def test_preserves_dtype_and_device(self, dtype: torch.dtype) -> None:
        """Metric tensors preserve the shared input dtype and device."""
        observations = _make_observations(dtype=dtype)

        result = prediction_metrics(observations, observations + 0.1)

        assert result.r2.dtype == dtype
        assert result.mean_squared_error.dtype == dtype
        assert result.r2.device.type == "cpu"
        assert result.mean_squared_error.device.type == "cpu"

    def test_preserves_autograd_paths(self) -> None:
        """Both metrics remain differentiable through values and predictions."""
        observations = _make_observations().requires_grad_()
        predictions = (observations.detach() + 0.1).requires_grad_()
        result = prediction_metrics(observations, predictions)

        gradients = torch.autograd.grad(
            result.r2 + result.mean_squared_error,
            (observations, predictions),
        )

        for gradient in gradients:
            assert torch.isfinite(gradient).all()
            assert torch.count_nonzero(gradient) > 0


class TestPredictionMetricsValidation:
    """Tests for prediction-metric input validation."""

    @pytest.mark.parametrize(
        ("name", "value", "match"),
        [
            ("observations", object(), "observations must be a torch.Tensor"),
            (
                "observations",
                torch.ones(3, 2, dtype=torch.int64),
                "floating-point",
            ),
            ("predictions", object(), "predictions must be a torch.Tensor"),
            (
                "predictions",
                torch.ones(3, 2, dtype=torch.int64),
                "floating-point",
            ),
        ],
    )
    def test_rejects_invalid_input_types(
        self,
        name: str,
        value: object,
        match: str,
    ) -> None:
        """Metric inputs must be floating-point tensors."""
        arguments = {
            "observations": torch.ones(3, 2),
            "predictions": torch.ones(3, 2),
        }
        arguments[name] = value

        with pytest.raises(TypeError, match=match):
            prediction_metrics(**arguments)  # type: ignore[arg-type]

    @pytest.mark.parametrize(
        ("observations", "predictions", "match"),
        [
            (torch.ones(3), torch.ones(3, 1), "observations must have shape"),
            (torch.ones(3, 0), torch.ones(3, 0), "observations must have shape"),
            (torch.ones(3, 1), torch.ones(3), "predictions must have shape"),
            (torch.ones(1, 2), torch.ones(1, 2), "at least two samples"),
            (torch.ones(3, 2), torch.ones(3, 3), "identical shapes"),
        ],
    )
    def test_rejects_incompatible_shapes(
        self,
        observations: torch.Tensor,
        predictions: torch.Tensor,
        match: str,
    ) -> None:
        """Metric inputs must have compatible nonempty matrix shapes."""
        with pytest.raises(ValueError, match=match):
            prediction_metrics(observations, predictions)

    def test_rejects_mismatched_dtype(self) -> None:
        """Metric inputs must share one dtype."""
        with pytest.raises(ValueError, match="identical dtypes"):
            prediction_metrics(
                torch.ones(3, 2, dtype=torch.float32),
                torch.ones(3, 2, dtype=torch.float64),
            )

    def test_rejects_mismatched_device(self) -> None:
        """Metric inputs must reside on one device."""
        with pytest.raises(ValueError, match="same device"):
            prediction_metrics(
                torch.ones(3, 2),
                torch.ones(3, 2, device="meta"),
            )


class TestLeaveGroupOutPredictivePerformance:
    """Tests for composed leave-group-out predictive performance."""

    def test_matches_metrics_from_explicit_predictions(self) -> None:
        """The workflow scores the shared leave-group-out predictions."""
        observations = _make_observations()
        posterior = _make_observation_posterior()
        prediction_group_layout = GroupLayout((2, 1, 2))
        predictions = predict_leave_group_out(
            observations,
            posterior,
            prediction_group_layout=prediction_group_layout,
        )
        expected = prediction_metrics(observations, predictions)

        actual = leave_group_out_predictive_performance(
            observations,
            posterior,
            prediction_group_layout=prediction_group_layout,
        )

        torch.testing.assert_close(actual.r2, expected.r2)
        torch.testing.assert_close(
            actual.mean_squared_error,
            expected.mean_squared_error,
        )
