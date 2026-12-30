"""Test group factor analysis CAVI solver behavior."""

from dataclasses import replace
from functools import partial
from typing import Literal

import pytest
import torch

from latents.data import GroupLayout
from latents.gfa.functional import gfa_cavi_step, gfa_elbo
from latents.gfa.fitting.initialization import initialize_gfa_variational_state
from latents.gfa.fitting.solvers import (
    CAVI,
    GFACAVIConfiguration,
    GFACAVISolverState,
)
from latents.gfa.fitting.solvers.cavi import _convergence_status
from latents.gfa.fitting.variational import GFAVariationalState
from latents.observation.gaussian import BayesianGaussianObservationPrior


def _make_observations(dtype: torch.dtype = torch.float64) -> torch.Tensor:
    """Construct nonconstant feature-last observations."""
    return torch.tensor(
        [[1.0, 2.0, -1.0], [-1.0, 1.0, 2.0], [2.0, -2.0, 1.0], [0.0, 3.0, -2.0]],
        dtype=dtype,
    )


def _make_prior(
    *,
    dtype: torch.dtype = torch.float64,
    loading_mask: torch.Tensor | None = None,
) -> BayesianGaussianObservationPrior:
    """Construct a homogeneous prior for a small overcomplete problem."""
    prior = BayesianGaussianObservationPrior.homogeneous(
        GroupLayout((2, 1)),
        4,
        ard_shape=1.0,
        ard_rate=1.0,
        offset_precision=2.0,
        noise_precision_shape=1.0,
        noise_precision_rate=1.0,
        dtype=dtype,
    )
    if loading_mask is None:
        return prior
    return replace(prior, loading_mask=loading_mask)


def _make_generator(seed: int = 7) -> torch.Generator:
    """Construct an independently seeded generator."""
    return torch.Generator().manual_seed(seed)


def _variational_tensors(
    variational_state: GFAVariationalState,
) -> tuple[torch.Tensor, ...]:
    """Collect posterior tensors for comparison or graph checks."""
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


def _make_partial_run(
    observations: torch.Tensor,
    prior: BayesianGaussianObservationPrior,
    *,
    initial: GFAVariationalState | None = None,
) -> GFACAVISolverState:
    """Run the first two coordinate cycles of a deterministic fit."""
    solver = CAVI(
        max_iterations=2,
        relative_tolerance=0.0,
        absolute_tolerance=0.0,
    )
    if initial is not None:
        return solver.solve(observations, prior, initial=initial)
    return solver.solve(observations, prior, generator=_make_generator())


class TestCAVI:
    """Tests for complete coordinate ascent variational inference runs."""

    def test_uses_documented_default_configuration(self) -> None:
        """Default settings favor convergence in ordinary fitting problems."""
        solver = CAVI()

        assert solver.max_iterations == 10_000
        assert solver.relative_tolerance == 1e-6
        assert solver.absolute_tolerance == 0.0
        assert solver.minimum_private_variance_fraction == 1e-3
        assert solver.execution == "eager"

    def test_compiled_execution_matches_eager(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Compiled full-graph execution preserves a complete solver result."""
        observations = _make_observations()
        prior = _make_prior()
        initial = initialize_gfa_variational_state(
            observations, prior, generator=_make_generator()
        )
        expected = CAVI(
            max_iterations=2,
            relative_tolerance=0.0,
            execution="eager",
        ).solve(observations, prior, initial=initial)
        # Exercise full-graph capture without adding Inductor code-generation
        # time to the ordinary test suite.
        compile_with_eager_backend = partial(torch.compile, backend="eager")
        monkeypatch.setattr(torch, "compile", compile_with_eager_backend)

        actual = CAVI(
            max_iterations=2,
            relative_tolerance=0.0,
            execution="compiled",
        ).solve(observations, prior, initial=initial)

        assert actual.status == expected.status
        torch.testing.assert_close(actual.history.elbo, expected.history.elbo)
        for actual_tensor, expected_tensor in zip(
            _variational_tensors(actual.variational_state),
            _variational_tensors(expected.variational_state),
            strict=True,
        ):
            torch.testing.assert_close(actual_tensor, expected_tensor)

    def test_fresh_solve_uses_default_generator(self) -> None:
        """An omitted generator follows PyTorch's reproducible global stream."""
        observations = _make_observations()
        prior = _make_prior()
        solver = CAVI(max_iterations=1)

        with torch.random.fork_rng():
            torch.manual_seed(31)
            first = solver.solve(observations, prior)
            torch.manual_seed(31)
            second = solver.solve(observations, prior)

        torch.testing.assert_close(first.history.elbo, second.history.elbo)
        for first_tensor, second_tensor in zip(
            _variational_tensors(first.variational_state),
            _variational_tensors(second.variational_state),
            strict=True,
        ):
            torch.testing.assert_close(first_tensor, second_tensor)

    @pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
    @pytest.mark.parametrize("structural_mask", [False, True])
    def test_matches_explicit_coordinate_cycles(
        self, dtype: torch.dtype, structural_mask: bool
    ) -> None:
        """A warm-start solve matches ordered updates across mask paths."""
        observations = _make_observations(dtype)
        loading_mask = None
        if structural_mask:
            loading_mask = torch.tensor(
                [[True, False, True, False], [False, True, True, False]]
            )
        prior = _make_prior(dtype=dtype, loading_mask=loading_mask)
        initial = initialize_gfa_variational_state(
            observations, prior, generator=_make_generator(12)
        )
        result = CAVI(max_iterations=4, relative_tolerance=0.0).solve(
            observations, prior, initial=initial
        )

        # Reproduce the solver trajectory from the public numerical kernels.
        minimum_private_variance = (0.001 * observations.var(dim=0)).clamp_min(
            torch.finfo(dtype).eps
        )
        expected_variational_state = initial
        expected_history = [gfa_elbo(observations, initial, prior)]
        for _ in range(4):
            expected_variational_state = gfa_cavi_step(
                observations,
                expected_variational_state,
                prior,
                minimum_private_variance=minimum_private_variance,
            )
            expected_history.append(
                gfa_elbo(observations, expected_variational_state, prior)
            )

        assert result.status.completed_iterations == 4
        assert result.status.stop_reason == "max_iterations"
        assert not result.status.converged
        torch.testing.assert_close(
            result.history.elbo,
            torch.stack(expected_history),
            rtol=0,
            atol=0,
        )
        assert result.convergence_baseline == expected_history[2].item()
        torch.testing.assert_close(
            result.minimum_private_variance, minimum_private_variance
        )
        for actual, expected in zip(
            _variational_tensors(result.variational_state),
            _variational_tensors(expected_variational_state),
            strict=True,
        ):
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        assert result.history.elbo.dtype == dtype
        assert result.history.elbo.device == observations.device

    def test_fresh_solve_matches_explicit_initialization(self) -> None:
        """Fresh and equivalent warm-start solves follow the same trajectory."""
        observations = _make_observations()
        prior = _make_prior()
        solver = CAVI(max_iterations=2)
        initial = initialize_gfa_variational_state(
            observations, prior, generator=_make_generator(5)
        )

        warm_result = solver.solve(observations, prior, initial=initial)
        fresh_result = solver.solve(observations, prior, generator=_make_generator(5))

        torch.testing.assert_close(
            warm_result.history.elbo, fresh_result.history.elbo, rtol=0, atol=0
        )
        for warm, fresh in zip(
            _variational_tensors(warm_result.variational_state),
            _variational_tensors(fresh_result.variational_state),
            strict=True,
        ):
            torch.testing.assert_close(warm, fresh, rtol=0, atol=0)

    def test_warm_start_does_not_consume_generator(self) -> None:
        """A warm start leaves an optional generator unchanged."""
        observations = _make_observations()
        prior = _make_prior()
        initial = initialize_gfa_variational_state(
            observations, prior, generator=_make_generator()
        )
        generator = _make_generator(9)
        generator_state = generator.get_state().clone()

        CAVI(max_iterations=1).solve(
            observations, prior, initial=initial, generator=generator
        )

        assert torch.equal(generator.get_state(), generator_state)

    def test_does_not_mutate_inputs(self) -> None:
        """Solving leaves observations and the warm-start iterate unchanged."""
        observations = _make_observations()
        prior = _make_prior()
        initial = initialize_gfa_variational_state(
            observations, prior, generator=_make_generator()
        )
        original_observations = observations.clone()
        original_tensors = tuple(
            tensor.clone() for tensor in _variational_tensors(initial)
        )

        CAVI(max_iterations=2).solve(observations, prior, initial=initial)

        torch.testing.assert_close(observations, original_observations)
        for actual, expected in zip(
            _variational_tensors(initial), original_tensors, strict=True
        ):
            torch.testing.assert_close(actual, expected)

    def test_returns_tensors_without_autograd_history(self) -> None:
        """The eager solver returns tensors detached from its inputs."""
        observations = _make_observations().requires_grad_()
        result = CAVI(max_iterations=2).solve(
            observations, _make_prior(), generator=_make_generator()
        )

        output_tensors = (
            result.history.elbo,
            result.minimum_private_variance,
            *_variational_tensors(result.variational_state),
        )
        for tensor in output_tensors:
            assert not tensor.requires_grad
            assert tensor.grad_fn is None

    def test_applies_minimum_private_variance(self) -> None:
        """The solver bounds an otherwise smaller fitted private variance."""
        observations = _make_observations()
        prior = _make_prior()
        # A concentrated high-precision prior makes the unconstrained private
        # variance smaller than the deliberately high data-relative bound.
        prior = replace(
            prior,
            noise_precision_shape=torch.full_like(prior.noise_precision_shape, 100.0),
            noise_precision_rate=torch.ones_like(prior.noise_precision_rate),
        )
        result = CAVI(max_iterations=2, minimum_private_variance_fraction=0.5).solve(
            observations, prior, generator=_make_generator()
        )

        noise_posterior = result.variational_state.observation_posterior.noise_precision
        private_variance = noise_posterior.rate / noise_posterior.shape
        assert result.status.private_variance_floor_applied
        assert torch.all(private_variance >= result.minimum_private_variance)
        assert torch.any(
            torch.isclose(private_variance, result.minimum_private_variance)
        )

    def test_preserves_structural_loading_mask(self) -> None:
        """Inactive loading entries remain zero through repeated cycles."""
        observations = _make_observations()
        loading_mask = torch.tensor(
            [[True, False, True, False], [False, False, False, False]]
        )
        prior = _make_prior(loading_mask=loading_mask)
        result = CAVI(max_iterations=3).solve(
            observations, prior, generator=_make_generator()
        )

        loading_posterior = result.variational_state.observation_posterior.loading
        observation_mask = loading_posterior.observation_loading_mask
        # A covariance entry is active only when both of its latent dimensions
        # are active for the corresponding observation row.
        covariance_mask = observation_mask.unsqueeze(-1) & observation_mask.unsqueeze(
            -2
        )
        assert torch.equal(loading_posterior.loading_mask, loading_mask)
        assert torch.count_nonzero(loading_posterior.mean[~observation_mask]) == 0
        assert (
            torch.count_nonzero(loading_posterior.covariance_factor[~covariance_mask])
            == 0
        )

    def test_constant_observations_receive_positive_variance_bound(self) -> None:
        """A constant feature receives the dtype's smallest effective bound."""
        observations = _make_observations()
        observations[:, 0] = 0
        result = CAVI(max_iterations=2).solve(
            observations, _make_prior(), generator=_make_generator()
        )

        assert result.minimum_private_variance[0] == torch.finfo(observations.dtype).eps
        assert torch.isfinite(result.history.elbo).all()

    def test_stops_after_baseline_when_tolerance_is_met(self) -> None:
        """Convergence can stop the first cycle after baseline construction."""
        observations = _make_observations()
        prior = _make_prior()
        initial = initialize_gfa_variational_state(
            observations, prior, generator=_make_generator()
        )
        minimum_private_variance = (0.001 * observations.var(dim=0)).clamp_min(
            torch.finfo(observations.dtype).eps
        )

        # Derive the threshold from the first cycle eligible for convergence.
        variational_state = initial
        previous_elbo = gfa_elbo(observations, variational_state, prior)
        for _ in range(3):
            variational_state = gfa_cavi_step(
                observations,
                variational_state,
                prior,
                minimum_private_variance=minimum_private_variance,
            )
            current_elbo = gfa_elbo(observations, variational_state, prior)
            third_cycle_change = abs((current_elbo - previous_elbo).item())
            previous_elbo = current_elbo

        result = CAVI(
            max_iterations=4,
            absolute_tolerance=third_cycle_change,
            relative_tolerance=0.0,
        ).solve(observations, prior, initial=initial)

        assert result.status.completed_iterations == 3
        assert result.status.converged


class TestCAVIContinuation:
    """Tests for seamless continuation from a completed coordinate cycle."""

    def test_records_trajectory_configuration(self) -> None:
        """A result records the settings needed to validate continuation."""
        observations = _make_observations()
        prior = _make_prior()
        solver = CAVI(
            max_iterations=2,
            relative_tolerance=2e-6,
            absolute_tolerance=1e-8,
            minimum_private_variance_fraction=2e-3,
        )

        result = solver.solve(observations, prior, generator=_make_generator())

        assert result.configuration == GFACAVIConfiguration(
            relative_tolerance=2e-6,
            absolute_tolerance=1e-8,
            minimum_private_variance_fraction=2e-3,
            execution="eager",
        )

    def test_matches_uninterrupted_fixed_length_trajectory(self) -> None:
        """A continued run exactly matches an uninterrupted run."""
        observations = _make_observations()
        prior = _make_prior()
        initial = initialize_gfa_variational_state(
            observations, prior, generator=_make_generator()
        )
        uninterrupted = CAVI(
            max_iterations=6,
            relative_tolerance=0.0,
            absolute_tolerance=0.0,
        ).solve(observations, prior, initial=initial)
        partial = _make_partial_run(observations, prior, initial=initial)

        continued = CAVI(
            max_iterations=6,
            relative_tolerance=0.0,
            absolute_tolerance=0.0,
        ).solve(observations, prior, resume=partial)

        assert continued.status == uninterrupted.status
        assert continued.configuration == uninterrupted.configuration
        assert continued.convergence_baseline == uninterrupted.convergence_baseline
        torch.testing.assert_close(
            continued.history.elbo, uninterrupted.history.elbo, rtol=0, atol=0
        )
        torch.testing.assert_close(
            continued.minimum_private_variance,
            uninterrupted.minimum_private_variance,
            rtol=0,
            atol=0,
        )
        for actual, expected in zip(
            _variational_tensors(continued.variational_state),
            _variational_tensors(uninterrupted.variational_state),
            strict=True,
        ):
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    @pytest.mark.parametrize("stop_reason", [None, "interrupted"])
    def test_continues_resumable_statuses(
        self, stop_reason: Literal["interrupted"] | None
    ) -> None:
        """Active and interrupted snapshots continue from the same boundary."""
        observations = _make_observations()
        prior = _make_prior()
        partial = _make_partial_run(observations, prior)
        expected = CAVI(
            max_iterations=4,
            relative_tolerance=0.0,
            absolute_tolerance=0.0,
        ).solve(observations, prior, resume=partial)
        resumable = replace(
            partial,
            status=replace(partial.status, stop_reason=stop_reason),
        )

        actual = CAVI(
            max_iterations=4,
            relative_tolerance=0.0,
            absolute_tolerance=0.0,
        ).solve(observations, prior, resume=resumable)

        assert actual.status == expected.status
        torch.testing.assert_close(
            actual.history.elbo, expected.history.elbo, rtol=0, atol=0
        )
        for actual_tensor, expected_tensor in zip(
            _variational_tensors(actual.variational_state),
            _variational_tensors(expected.variational_state),
            strict=True,
        ):
            torch.testing.assert_close(actual_tensor, expected_tensor, rtol=0, atol=0)

    @pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
    def test_preserves_convergence_iteration_despite_roundoff(
        self, dtype: torch.dtype, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Rounding during validation leaves the next stopping decision unchanged."""
        observations = _make_observations(dtype)
        prior = _make_prior(dtype=dtype)
        initial = initialize_gfa_variational_state(
            observations, prior, generator=_make_generator()
        )
        minimum_private_variance = (0.001 * observations.var(dim=0)).clamp_min(
            torch.finfo(observations.dtype).eps
        )

        # Set the tolerance to the change on the first convergence-eligible cycle.
        variational_state = initial
        previous_elbo = gfa_elbo(observations, variational_state, prior)
        for _ in range(3):
            variational_state = gfa_cavi_step(
                observations,
                variational_state,
                prior,
                minimum_private_variance=minimum_private_variance,
            )
            current_elbo = gfa_elbo(observations, variational_state, prior)
            third_cycle_change = abs((current_elbo - previous_elbo).item())
            previous_elbo = current_elbo

        full_solver = CAVI(
            max_iterations=4,
            relative_tolerance=0.0,
            absolute_tolerance=third_cycle_change,
        )
        uninterrupted = full_solver.solve(observations, prior, initial=initial)
        partial = CAVI(
            max_iterations=2,
            relative_tolerance=0.0,
            absolute_tolerance=third_cycle_change,
        ).solve(observations, prior, initial=initial)

        # Simulate an ELBO recomputation one representable value below the
        # recorded one. Using it for convergence would put the next increase
        # just above the tolerance and delay stopping by an iteration.
        recorded = partial.history.elbo[-1]
        recomputed = torch.nextafter(recorded, torch.full_like(recorded, -torch.inf))
        monkeypatch.setattr(
            "latents.gfa.fitting.solvers.cavi.gfa_elbo", lambda *_: recomputed
        )
        continued = full_solver.solve(observations, prior, resume=partial)

        assert uninterrupted.status.completed_iterations == 3
        assert continued.status == uninterrupted.status
        torch.testing.assert_close(
            continued.history.elbo, uninterrupted.history.elbo, rtol=0, atol=0
        )

    @pytest.mark.parametrize(
        ("field", "value"),
        [
            ("relative_tolerance", 1e-5),
            ("absolute_tolerance", 1e-5),
            ("minimum_private_variance_fraction", 2e-3),
            ("execution", "compiled"),
        ],
    )
    def test_rejects_changed_trajectory_settings(
        self, field: str, value: float | str
    ) -> None:
        """Continuation requires the original numerical and stopping policies."""
        observations = _make_observations()
        prior = _make_prior()
        partial = _make_partial_run(observations, prior)
        solver = replace(
            CAVI(
                max_iterations=4,
                relative_tolerance=0.0,
                absolute_tolerance=0.0,
            ),
            **{field: value},
        )

        with pytest.raises(ValueError, match="trajectory settings"):
            solver.solve(observations, prior, resume=partial)

    def test_requires_larger_total_iteration_limit(self) -> None:
        """The total cycle limit must exceed the number already completed."""
        observations = _make_observations()
        prior = _make_prior()
        partial = _make_partial_run(observations, prior)

        with pytest.raises(ValueError, match="max_iterations"):
            CAVI(
                max_iterations=2,
                relative_tolerance=0.0,
                absolute_tolerance=0.0,
            ).solve(observations, prior, resume=partial)

    def test_rejects_invalid_resume_type(self) -> None:
        """The resume argument accepts only a complete CAVI solver result."""
        with pytest.raises(TypeError, match="resume"):
            CAVI(max_iterations=4).solve(  # type: ignore[arg-type]
                _make_observations(),
                _make_prior(),
                resume=object(),
            )

    def test_rejects_converged_run(self) -> None:
        """A run that already converged cannot resume as the same fit."""
        observations = _make_observations()
        prior = _make_prior()
        partial = _make_partial_run(observations, prior)
        # Change only the terminal status to isolate the continuation guard from
        # the independently tested convergence calculation.
        converged = replace(
            partial,
            status=replace(partial.status, stop_reason="converged"),
        )

        with pytest.raises(ValueError, match="converged"):
            CAVI(
                max_iterations=4,
                relative_tolerance=0.0,
                absolute_tolerance=0.0,
            ).solve(observations, prior, resume=converged)

    def test_rejects_resume_with_warm_start(self) -> None:
        """A continuation cannot also warm-start a new run."""
        observations = _make_observations()
        prior = _make_prior()
        partial = _make_partial_run(observations, prior)

        with pytest.raises(ValueError, match="mutually exclusive"):
            CAVI(
                max_iterations=4,
                relative_tolerance=0.0,
                absolute_tolerance=0.0,
            ).solve(
                observations,
                prior,
                initial=partial.variational_state,
                resume=partial,
            )

    def test_rejects_resume_with_generator(self) -> None:
        """A continuation cannot also request fresh initialization."""
        observations = _make_observations()
        prior = _make_prior()
        partial = _make_partial_run(observations, prior)

        with pytest.raises(ValueError, match="mutually exclusive"):
            CAVI(
                max_iterations=4,
                relative_tolerance=0.0,
                absolute_tolerance=0.0,
            ).solve(
                observations,
                prior,
                generator=_make_generator(),
                resume=partial,
            )

    @pytest.mark.parametrize("value", [torch.inf, -torch.inf, torch.nan])
    def test_rejects_nonfinite_recorded_elbo(self, value: float) -> None:
        """A non-finite ELBO cannot pass the roundoff check."""
        observations = _make_observations()
        prior = _make_prior()
        partial = _make_partial_run(observations, prior)
        partial.history.elbo[-1] = value

        with pytest.raises(ValueError, match="objective"):
            CAVI(max_iterations=4, relative_tolerance=0.0).solve(
                observations, prior, resume=partial
            )

    def test_rejects_changed_observations(self) -> None:
        """Changed observations cannot resume an existing fit."""
        observations = _make_observations()
        prior = _make_prior()
        partial = _make_partial_run(observations, prior)
        changed_observations = observations.clone()
        changed_observations[0, 0] += 0.25

        with pytest.raises(ValueError, match="objective"):
            CAVI(
                max_iterations=4,
                relative_tolerance=0.0,
                absolute_tolerance=0.0,
            ).solve(changed_observations, prior, resume=partial)

    def test_rejects_changed_prior(self) -> None:
        """A changed prior cannot resume an existing fit."""
        observations = _make_observations()
        prior = _make_prior()
        partial = _make_partial_run(observations, prior)
        changed_prior = replace(prior, ard_rate=1.01 * prior.ard_rate)

        with pytest.raises(ValueError, match="objective"):
            CAVI(
                max_iterations=4,
                relative_tolerance=0.0,
                absolute_tolerance=0.0,
            ).solve(observations, changed_prior, resume=partial)


class TestConvergenceStatus:
    """Tests for the scalar convergence policy."""

    @pytest.mark.parametrize(
        (
            "current_elbo",
            "previous_elbo",
            "baseline",
            "absolute_tolerance",
            "relative_tolerance",
            "converged",
            "decreased",
        ),
        [
            (2.0, 2.0, 2.0, 0.0, 0.0, True, False),
            (2.01, 2.0, 2.0, 0.02, 0.0, True, False),
            (2.01, 2.0, 2.0, 0.0, 0.0, False, False),
            (3.05, 3.0, 2.0, 0.0, 0.1, True, False),
            (103.05, 103.0, 102.0, 0.0, 0.1, True, False),
            (1.0, 2.0, 2.0, 100.0, 0.0, False, True),
            (2.0 - 1e-15, 2.0, 2.0, 1e-12, 0.0, True, False),
        ],
    )
    def test_policy(
        self,
        current_elbo: float,
        previous_elbo: float,
        baseline: float,
        absolute_tolerance: float,
        relative_tolerance: float,
        converged: bool,
        decreased: bool,
    ) -> None:
        """Absolute, relative, and decrease decisions remain independent."""
        result = _convergence_status(
            current_elbo,
            previous_elbo,
            baseline,
            absolute_tolerance=absolute_tolerance,
            relative_tolerance=relative_tolerance,
            epsilon=torch.finfo(torch.float64).eps,
        )

        assert result == (converged, decreased)


class TestCAVIValidation:
    """Tests for solver configuration and input validation."""

    @pytest.mark.parametrize(
        ("field", "value", "error"),
        [
            ("max_iterations", True, TypeError),
            ("max_iterations", 0, ValueError),
            ("absolute_tolerance", 1, TypeError),
            ("relative_tolerance", -0.1, ValueError),
            ("relative_tolerance", float("nan"), ValueError),
            ("minimum_private_variance_fraction", 0.0, ValueError),
            ("minimum_private_variance_fraction", 1.0, ValueError),
            ("execution", None, TypeError),
            ("execution", "optimized", ValueError),
        ],
    )
    def test_rejects_invalid_settings(
        self,
        field: str,
        value: object,
        error: type[Exception],
    ) -> None:
        """Solver settings obey their documented types and ranges."""
        with pytest.raises(error, match=field):
            CAVI(**{field: value})  # type: ignore[arg-type]

    @pytest.mark.parametrize(
        ("observations", "error"),
        [
            (None, TypeError),
            (torch.ones(2, 3, dtype=torch.int64), TypeError),
            (torch.ones(1, 3), ValueError),
            (torch.ones(2, 2, 3), ValueError),
            (torch.full((2, 3), float("nan")), ValueError),
        ],
    )
    def test_rejects_invalid_observations(
        self, observations: object, error: type[Exception]
    ) -> None:
        """Invalid data fail before initialization or iteration."""
        with pytest.raises(error, match="observations"):
            CAVI().solve(observations, _make_prior())  # type: ignore[arg-type]

    def test_rejects_invalid_prior_type(self) -> None:
        """Observation priors use the prescribed probabilistic container."""
        with pytest.raises(TypeError, match="observation_prior"):
            CAVI().solve(  # type: ignore[arg-type]
                _make_observations(), object(), generator=_make_generator()
            )

    def test_rejects_invalid_warm_start_type(self) -> None:
        """Warm starts use the prescribed variational-state container."""
        with pytest.raises(TypeError, match="initial"):
            CAVI().solve(  # type: ignore[arg-type]
                _make_observations(), _make_prior(), initial=object()
            )

    def test_rejects_incompatible_warm_start_mask(self) -> None:
        """Warm starts must match prior topology before the first update."""
        observations = _make_observations()
        prior = _make_prior()
        initial = initialize_gfa_variational_state(
            observations, prior, generator=_make_generator()
        )
        prior = replace(prior, loading_mask=torch.zeros_like(prior.loading_mask))

        with pytest.raises(ValueError, match="loading masks"):
            CAVI().solve(observations, prior, initial=initial)

    @pytest.mark.parametrize("mismatch", ["shape", "dtype", "device"])
    def test_rejects_incompatible_warm_start_data(self, mismatch: str) -> None:
        """Warm starts undergo dimension, dtype, and device validation."""
        observations = _make_observations()
        prior = _make_prior()
        initial = initialize_gfa_variational_state(
            observations, prior, generator=_make_generator()
        )
        if mismatch == "shape":
            observations = observations[:2]
        elif mismatch == "dtype":
            observations = observations.float()
        else:
            prior = replace(
                prior,
                ard_shape=prior.ard_shape.to("meta"),
                ard_rate=prior.ard_rate.to("meta"),
                offset_precision=prior.offset_precision.to("meta"),
                noise_precision_shape=prior.noise_precision_shape.to("meta"),
                noise_precision_rate=prior.noise_precision_rate.to("meta"),
                loading_mask=prior.loading_mask.to("meta"),
            )
        match = {"shape": "dimensions", "dtype": "dtypes", "device": "device"}[mismatch]

        with pytest.raises(ValueError, match=match):
            CAVI().solve(observations, prior, initial=initial)

    def test_rejects_nonfinite_initial_objective(self) -> None:
        """A non-finite initial objective fails before the first cycle."""
        observations = _make_observations()
        prior = _make_prior()
        initial = initialize_gfa_variational_state(
            observations, prior, generator=_make_generator()
        )
        invalid_latent_posterior = replace(
            initial.latent_posterior,
            mean=torch.full_like(initial.latent_posterior.mean, float("nan")),
        )
        initial = replace(initial, latent_posterior=invalid_latent_posterior)

        with pytest.raises(FloatingPointError, match="Starting ELBO"):
            CAVI().solve(observations, prior, initial=initial)
