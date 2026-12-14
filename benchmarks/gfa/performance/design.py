"""Workload designs for group factor analysis performance studies."""

from dataclasses import dataclass, replace
from typing import Literal

from benchmarks._common.design import Sweep
from benchmarks._common.validation import (
    validate_positive_finite_float,
    validate_positive_integer,
)
from benchmarks.gfa.performance.workloads import GFAWorkload

_SAMPLE_COUNTS = Sweep(1_000, (250, 500, 1_000, 2_000, 4_000, 8_000))
_OBSERVATION_DIMS = Sweep(200, (50, 100, 200, 400, 800, 1_200, 1_600))
_FITTED_LATENT_DIMS = Sweep(20, (5, 10, 20, 30, 40, 60, 80))
_GROUP_COUNTS = Sweep(4, (1, 2, 4, 5, 10, 20))

_ScalingSweep = Literal[
    "baseline", "n_samples", "observation_dim", "fitted_latent_dim", "n_groups"
]


@dataclass(frozen=True, slots=True)
class ScalingDesign:
    """Configure numerical iteration scaling for four workload dimensions.

    Parameters
    ----------
    n_samples : Sweep of int
        Number of observation samples, with at least two samples per case.
    observation_dim : Sweep of int
        Total number of observed features across all groups.
    fitted_latent_dim : Sweep of int
        Number of latent dimensions in the fitted model.
    n_groups : Sweep of int
        Number of fitted observation groups, at fixed total observed dimensionality.
    generating_latent_dim : int, default 5
        Number of latent dimensions used to generate the source observations.
    signal_to_noise_ratio : float, default 1.0
        Target signal-to-noise ratio in each generating group.
    simulation_seed : int, default 31
        Nonnegative seed for the source observations.
    initialization_seed : int, default 7
        Nonnegative seed for initializing each fitting workload.

    Raises
    ------
    TypeError
        If any field has the wrong type.
    ValueError
        If a case would have fewer than two samples or an empty group, or if
        the generating latent dimensionality, signal-to-noise ratio, or seeds
        are outside their valid ranges.

    Notes
    -----
    The four default values define one baseline. Each sweep varies one
    dimension at a time and keeps the other three at their defaults.
    """

    n_samples: Sweep[int] = _SAMPLE_COUNTS
    observation_dim: Sweep[int] = _OBSERVATION_DIMS
    fitted_latent_dim: Sweep[int] = _FITTED_LATENT_DIMS
    n_groups: Sweep[int] = _GROUP_COUNTS
    # Keep the generating dimensionality within the smallest default fitted width.
    generating_latent_dim: int = 5
    signal_to_noise_ratio: float = 1.0
    simulation_seed: int = 31
    initialization_seed: int = 7

    def __post_init__(self) -> None:
        for name in ("n_samples", "observation_dim", "fitted_latent_dim", "n_groups"):
            sweep = getattr(self, name)
            if not isinstance(sweep, Sweep) or type(sweep.default) is not int:
                msg = f"{name} must be a Sweep of integers."
                raise TypeError(msg)

        if min(self.n_samples.default, *self.n_samples.values) < 2:
            msg = "n_samples must be at least two in every case."
            raise ValueError(msg)
        if min(self.observation_dim.default, *self.observation_dim.values) < (
            self.n_groups.default
        ):
            msg = "Each observation_dim must allow a feature in every baseline group."
            raise ValueError(msg)
        if max(self.n_groups.values) > self.observation_dim.default:
            msg = "Each n_groups must fit within the baseline observation_dim."
            raise ValueError(msg)

        validate_positive_integer("generating_latent_dim", self.generating_latent_dim)
        validate_positive_finite_float(
            "signal_to_noise_ratio", self.signal_to_noise_ratio
        )
        for name in ("simulation_seed", "initialization_seed"):
            seed = getattr(self, name)
            if type(seed) is not int:
                msg = f"{name} must be an integer."
                raise TypeError(msg)
            if seed < 0:
                msg = f"{name} must be nonnegative."
                raise ValueError(msg)


@dataclass(frozen=True, slots=True)
class ScalingCase:
    """Describe a fitting workload in a scaling sweep.

    Parameters
    ----------
    sweep : str
        Quantity varied from the baseline, or `"baseline"` for the shared
        reference workload.
    workload : GFAWorkload
        Dimensions of the fitting problem.
    """

    sweep: _ScalingSweep
    workload: GFAWorkload


def scaling_cases(design: ScalingDesign) -> tuple[ScalingCase, ...]:
    """Expand the baseline and four sweeps into distinct workloads.

    Parameters
    ----------
    design : ScalingDesign
        Baseline dimensions and values to evaluate in each sweep.

    Returns
    -------
    tuple of ScalingCase
        The shared baseline followed by the varied workloads in sweep order.
    """
    baseline = _scaling_baseline_workload(design)
    cases = []
    for n_samples in design.n_samples.values:
        cases.append(ScalingCase("n_samples", replace(baseline, n_samples=n_samples)))

    for observation_dim in design.observation_dim.values:
        group_dims = _balanced_group_dims(observation_dim, baseline.n_groups)
        workload = replace(baseline, group_dims=group_dims)
        cases.append(ScalingCase("observation_dim", workload))

    for fitted_latent_dim in design.fitted_latent_dim.values:
        workload = replace(baseline, fitted_latent_dim=fitted_latent_dim)
        cases.append(ScalingCase("fitted_latent_dim", workload))

    # Redistribute the same features to isolate the cost of grouping.
    for n_groups in design.n_groups.values:
        group_dims = _balanced_group_dims(baseline.observation_dim, n_groups)
        cases.append(ScalingCase("n_groups", replace(baseline, group_dims=group_dims)))

    # Each sweep can list its baseline value. Measure that workload once.
    return (
        ScalingCase("baseline", baseline),
        *(case for case in cases if case.workload != baseline),
    )


@dataclass(frozen=True, slots=True)
class FitTimingCase:
    """Name a representative workload for complete-fit timing.

    Parameters
    ----------
    name : str
        Workload label used in reports.
    workload : GFAWorkload
        Dimensions of the fitting problem.
    """

    name: str
    workload: GFAWorkload


def fit_timing_cases(*, smoke: bool = False) -> tuple[FitTimingCase, ...]:
    """Return the three workloads for timing complete fits.

    Parameters
    ----------
    smoke : bool, default False
        Use small workloads with the same pairing as the full study.

    Returns
    -------
    tuple of FitTimingCase
        A Gallery-sized fit, the scaling baseline, and a fit with more samples.
    """
    if smoke:
        gallery = GFAWorkload(16, (3, 3, 3), 5)
        baseline = GFAWorkload(24, (4, 4, 4, 4), 6)
    else:
        # Match the training dimensions of the Gallery's fitting example.
        gallery = GFAWorkload(100, (10, 10, 10), 10)
        baseline = _scaling_baseline_workload(ScalingDesign())

    return (
        FitTimingCase("gallery_sized", gallery),
        FitTimingCase("scaling_baseline", baseline),
        FitTimingCase(
            "more_samples", replace(baseline, n_samples=4 * baseline.n_samples)
        ),
    )


def _scaling_baseline_workload(design: ScalingDesign) -> GFAWorkload:
    """Build the workload at the default of each scaling sweep."""
    return GFAWorkload(
        n_samples=design.n_samples.default,
        group_dims=_balanced_group_dims(
            design.observation_dim.default, design.n_groups.default
        ),
        fitted_latent_dim=design.fitted_latent_dim.default,
    )


def _balanced_group_dims(observation_dim: int, n_groups: int) -> tuple[int, ...]:
    """Divide observed features among groups with sizes differing by at most one."""
    minimum_size, remainder = divmod(observation_dim, n_groups)
    return (minimum_size + 1,) * remainder + (minimum_size,) * (n_groups - remainder)
