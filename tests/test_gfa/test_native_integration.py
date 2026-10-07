"""Test Group Factor Analysis workflows end to end."""

from dataclasses import dataclass

import pytest
import torch
from scipy.optimize import linear_sum_assignment

from latents.data import GroupLayout
from latents.gfa._analysis import analyze_dimensionality
from latents.gfa._model import GFAModel
from latents.gfa.fitting.result import GFAFitResult
from latents.gfa._simulation import GFASimulationConfiguration, GFASimulationResult
from latents.gfa._simulation import simulate as simulate_gfa
from latents.gfa.fitting.solvers import CAVI
from latents.observation.gaussian import (
    BayesianGaussianObservationPosterior,
    BayesianGaussianObservationPrior,
)

_GROUP_DIMS = (10, 10, 10)
_GENERATING_LATENT_DIM = 7
_FITTED_LATENT_DIM = 10
_N_SAMPLES = 100
_SIMULATION_SEED = 5
_FIT_SEED = 0
_TARGET_SIGNAL_TO_NOISE_RATIO = 1.0

_GENERATING_ARD_SHAPE = 100.0
_GENERATING_ARD_RATE = 100.0
# Tiny prior hyperparameters approximate the weak prior used in GFA examples.
_WEAK_PRIOR_VALUE = 1e-12
_RELATIVE_TOLERANCE = 1e-8
_MAX_ITERATIONS = 20_000
_MINIMUM_PRIVATE_VARIANCE_FRACTION = 1e-3


@dataclass(frozen=True, slots=True)
class _LoadingAlignment:
    """Describe fitted loading columns aligned to generating columns."""

    fitted_indices: torch.Tensor
    signs: torch.Tensor
    absolute_correlations: torch.Tensor


@dataclass(frozen=True, slots=True)
class _GFARecoveryCase:
    """Collect outputs from one fixed-seed simulation and fit."""

    simulation: GFASimulationResult
    posterior: BayesianGaussianObservationPosterior
    fit_result: GFAFitResult
    alignment: _LoadingAlignment


def _make_generating_prior() -> BayesianGaussianObservationPrior:
    """Construct a structured prior with seven known dimension types."""
    group_layout = GroupLayout(_GROUP_DIMS)
    loading_mask = torch.tensor(
        [
            [True, True, True, False, True, False, False],
            [True, True, False, True, False, True, False],
            [True, False, True, True, False, False, True],
        ]
    )
    return BayesianGaussianObservationPrior.structured(
        group_layout,
        ard_shape=torch.full(
            (group_layout.n_groups, _GENERATING_LATENT_DIM),
            _GENERATING_ARD_SHAPE,
            dtype=torch.float64,
        ),
        ard_rate=torch.full(
            (group_layout.n_groups, _GENERATING_LATENT_DIM),
            _GENERATING_ARD_RATE,
            dtype=torch.float64,
        ),
        offset_precision=torch.ones(group_layout.dim, dtype=torch.float64),
        noise_precision_shape=torch.ones(group_layout.dim, dtype=torch.float64),
        noise_precision_rate=torch.ones(group_layout.dim, dtype=torch.float64),
        loading_mask=loading_mask,
    )


def _make_fit_prior(group_layout: GroupLayout) -> BayesianGaussianObservationPrior:
    """Construct a weak homogeneous prior with redundant latent dimensions."""
    return BayesianGaussianObservationPrior.homogeneous(
        group_layout,
        _FITTED_LATENT_DIM,
        ard_shape=_WEAK_PRIOR_VALUE,
        ard_rate=_WEAK_PRIOR_VALUE,
        offset_precision=_WEAK_PRIOR_VALUE,
        noise_precision_shape=_WEAK_PRIOR_VALUE,
        noise_precision_rate=_WEAK_PRIOR_VALUE,
        dtype=torch.float64,
    )


def _align_loadings(
    generating_loading: torch.Tensor,
    fitted_loading: torch.Tensor,
) -> _LoadingAlignment:
    """Match fitted columns to generating columns by correlation and sign."""
    generating_centered = generating_loading - generating_loading.mean(dim=0)
    fitted_centered = fitted_loading - fitted_loading.mean(dim=0)

    # generating_centered.T: (generating_latent_dim, observation_dim)
    # fitted_centered: (observation_dim, fitted_latent_dim)
    # correlation: (generating_latent_dim, fitted_latent_dim)
    numerator = generating_centered.mT @ fitted_centered
    denominator = torch.linalg.vector_norm(generating_centered, dim=0)[:, None]
    denominator = (
        denominator
        * torch.linalg.vector_norm(
            fitted_centered,
            dim=0,
        )[None, :]
    )
    correlation = torch.where(
        denominator > 0,
        numerator / denominator,
        torch.zeros_like(numerator),
    )

    generating_indices, fitted_indices = linear_sum_assignment(
        -correlation.abs().detach().cpu().numpy()
    )
    generating_indices = torch.as_tensor(generating_indices, dtype=torch.long)
    fitted_indices = torch.as_tensor(fitted_indices, dtype=torch.long)

    # Store matches in generating-column order rather than relying on the
    # assignment solver's output ordering.
    fitted_by_generating = torch.empty(
        _GENERATING_LATENT_DIM,
        dtype=torch.long,
        device=fitted_loading.device,
    )
    fitted_by_generating[generating_indices.to(device=fitted_loading.device)] = (
        fitted_indices.to(device=fitted_loading.device)
    )
    matched_correlations = correlation[
        torch.arange(_GENERATING_LATENT_DIM, device=fitted_loading.device),
        fitted_by_generating,
    ]
    signs = torch.where(
        matched_correlations < 0,
        -torch.ones_like(matched_correlations),
        torch.ones_like(matched_correlations),
    )
    return _LoadingAlignment(
        fitted_indices=fitted_by_generating,
        signs=signs,
        absolute_correlations=matched_correlations.abs(),
    )


def _relative_subspace_error(
    generating_loading: torch.Tensor,
    fitted_loading: torch.Tensor,
) -> torch.Tensor:
    """Return generating-loading energy outside the fitted column space."""
    projection = fitted_loading @ torch.linalg.pinv(fitted_loading)
    residual = generating_loading - projection @ generating_loading
    return torch.linalg.matrix_norm(residual) / torch.linalg.matrix_norm(
        generating_loading
    )


@pytest.fixture(scope="module")
def gfa_recovery_case() -> _GFARecoveryCase:
    """Simulate and fit the fixed scientific recovery case once."""
    generating_prior = _make_generating_prior()
    simulation = simulate_gfa(
        GFASimulationConfiguration(
            n_samples=_N_SAMPLES,
            signal_to_noise_ratio=_TARGET_SIGNAL_TO_NOISE_RATIO,
            seed=_SIMULATION_SEED,
        ),
        generating_prior,
    )
    model = GFAModel.from_prior(_make_fit_prior(generating_prior.group_layout))
    fit_result = model.fit(
        simulation.observations,
        solver=CAVI(
            max_iterations=_MAX_ITERATIONS,
            relative_tolerance=_RELATIVE_TOLERANCE,
            minimum_private_variance_fraction=(_MINIMUM_PRIVATE_VARIANCE_FRACTION),
        ),
        generator=torch.Generator(device=simulation.observations.device).manual_seed(
            _FIT_SEED
        ),
    )
    posterior = model.observation_posterior
    alignment = _align_loadings(
        simulation.observation_parameters.params.loading,
        posterior.loading.mean,
    )
    return _GFARecoveryCase(
        simulation=simulation,
        posterior=posterior,
        fit_result=fit_result,
        alignment=alignment,
    )


@pytest.mark.fit
class TestGFARecovery:
    """Tests for scientific recovery across simulation, fitting, and analysis."""

    def test_fit_converges(self, gfa_recovery_case: _GFARecoveryCase) -> None:
        """The fixed recovery case satisfies the solver convergence criterion."""
        assert gfa_recovery_case.fit_result.status.converged

    def test_recovers_loading_structure(
        self,
        gfa_recovery_case: _GFARecoveryCase,
    ) -> None:
        """Fitted columns recover generating columns up to permutation and sign."""
        alignment = gfa_recovery_case.alignment
        generating_loading = (
            gfa_recovery_case.simulation.observation_parameters.params.loading
        )
        aligned_loading = (
            gfa_recovery_case.posterior.loading.mean[:, alignment.fitted_indices]
            * alignment.signs
        )

        # Fixed-seed validation gave a minimum correlation of 0.966 and a
        # relative subspace error of 0.172. These thresholds retain margin for
        # numerically equivalent fitting trajectories.
        assert torch.all(alignment.absolute_correlations > 0.9)
        assert _relative_subspace_error(generating_loading, aligned_loading) < 0.3

    def test_redundant_latents_have_negligible_loading_energy(
        self,
        gfa_recovery_case: _GFARecoveryCase,
    ) -> None:
        """Extra fitted dimensions explain a negligible share of loading energy."""
        expected_energy = (
            gfa_recovery_case.posterior.loading.expected_column_squared_norm
        )
        unmatched_mask = torch.ones(
            _FITTED_LATENT_DIM,
            dtype=torch.bool,
            device=expected_energy.device,
        )
        unmatched_mask[gfa_recovery_case.alignment.fitted_indices] = False

        unmatched_fraction = (
            expected_energy[:, unmatched_mask].sum() / expected_energy.sum()
        )
        # Less than 0.1% of total loading energy is a scale-independent
        # definition of negligible contribution for this recovery case.
        assert unmatched_fraction < 1e-3

    def test_recovers_groupwise_dimensionality(
        self,
        gfa_recovery_case: _GFARecoveryCase,
    ) -> None:
        """Dimensionality analysis recovers each generating group membership."""
        result = analyze_dimensionality(gfa_recovery_case.posterior)
        aligned_significance = result.significant_latent_mask[
            :, gfa_recovery_case.alignment.fitted_indices
        ]

        assert torch.equal(
            aligned_significance,
            gfa_recovery_case.simulation.observation_parameters.loading_mask,
        )
