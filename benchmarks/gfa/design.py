"""Experimental designs for group factor analysis benchmarks."""

import math
from dataclasses import dataclass
from typing import Generic, Literal, TypeVar

_SweepValueType = TypeVar("_SweepValueType", int, float)
RecoverySweepName = Literal[
    "n_samples",
    "observation_dim_per_group",
    "generating_latent_dim",
    "n_groups",
    "signal_to_noise_ratio",
]
DimensionalityAnalysisMethod = Literal["posterior_predictive", "posterior_mean"]

RECOVERY_SWEEP_NAMES: tuple[RecoverySweepName, ...] = (
    "n_samples",
    "observation_dim_per_group",
    "generating_latent_dim",
    "n_groups",
    "signal_to_noise_ratio",
)


def validate_repetition(repetition: int, n_repetitions: int) -> None:
    """Require an index within a study's configured repetitions.

    Parameters
    ----------
    repetition : int
        Zero-based repetition index to check.
    n_repetitions : int
        Positive repetition count from a validated study design.

    Raises
    ------
    TypeError
        If `repetition` has a type other than `int`.
    ValueError
        If `repetition` is outside `[0, n_repetitions)`.
    """
    if type(repetition) is not int:
        msg = "repetition must be an integer."
        raise TypeError(msg)
    if repetition < 0 or repetition >= n_repetitions:
        msg = f"repetition must be in [0, {n_repetitions})."
        raise ValueError(msg)


def _validate_positive_integer(name: str, value: object) -> None:
    """Require one positive integer design value."""
    if type(value) is not int:
        msg = f"{name} must be an integer."
        raise TypeError(msg)
    if value <= 0:
        msg = f"{name} must be positive."
        raise ValueError(msg)


def _validate_positive_float(name: str, value: object) -> None:
    """Require one positive finite floating-point design value."""
    if type(value) is not float:
        msg = f"{name} must be a float."
        raise TypeError(msg)
    if not math.isfinite(value) or value <= 0:
        msg = f"{name} must be positive and finite."
        raise ValueError(msg)


def _validate_positive_integer_tuple(name: str, values: object) -> None:
    """Require a nonempty tuple of positive integers."""
    if not isinstance(values, tuple) or any(type(value) is not int for value in values):
        msg = f"{name} must be a tuple of integers."
        raise TypeError(msg)
    if not values or any(value <= 0 for value in values):
        msg = f"{name} must contain positive values."
        raise ValueError(msg)


def _validate_positive_float_tuple(name: str, values: object) -> None:
    """Require a nonempty tuple of positive finite floats."""
    if not isinstance(values, tuple) or any(
        type(value) is not float for value in values
    ):
        msg = f"{name} must be a tuple of floats."
        raise TypeError(msg)
    if not values or any(not math.isfinite(value) or value <= 0 for value in values):
        msg = f"{name} must contain positive finite values."
        raise ValueError(msg)


@dataclass(frozen=True, slots=True)
class Sweep(Generic[_SweepValueType]):
    """Describe the default and evaluated values of one benchmark factor.

    Parameters
    ----------
    default : int or float
        Value used while another factor is varied.
    values : tuple of int or tuple of float
        Ordered unique values evaluated when this factor is varied.

    Raises
    ------
    TypeError
        If the default or values have incompatible numeric types.
    ValueError
        If values are empty, nonpositive, non-finite, or duplicated.
    """

    default: _SweepValueType
    values: tuple[_SweepValueType, ...]

    def __post_init__(self) -> None:
        if type(self.default) not in (int, float):
            msg = "default must be an integer or float."
            raise TypeError(msg)
        expected_type = type(self.default)
        if not isinstance(self.values, tuple) or any(
            type(value) is not expected_type for value in self.values
        ):
            msg = "values must be a tuple with the same numeric type as default."
            raise TypeError(msg)
        if not self.values:
            msg = "values must be nonempty."
            raise ValueError(msg)
        if any(
            not math.isfinite(value) or value <= 0
            for value in (self.default, *self.values)
        ):
            msg = "default and values must be positive and finite."
            raise ValueError(msg)
        if len(set(self.values)) != len(self.values):
            msg = "values must be unique."
            raise ValueError(msg)

    def to_dict(self) -> dict[str, int | float | list[int] | list[float]]:
        """Return a JSON-compatible representation of the sweep."""
        return {"default": self.default, "values": list(self.values)}


@dataclass(frozen=True, slots=True)
class RecoveryDesign:
    """Describe the one-factor-at-a-time GFA recovery study.

    Parameters
    ----------
    n_samples : Sweep of int
        Training-sample counts.
    observation_dim_per_group : Sweep of int
        Observed dimensions assigned to each group outside the group-count sweep.
    generating_latent_dim : Sweep of int
        Latent dimensions in the generating model.
    n_groups : Sweep of int
        Numbers of observation groups.
    signal_to_noise_ratio : Sweep of float
        Target signal-to-noise ratios (SNRs).
    group_count_total_observation_dim : int
        Total observation dimensionality held fixed during the group-count sweep.
        Every value in `n_groups` must divide this value exactly.
    n_repetitions : int
        Number of independent simulation repetitions per condition.
    held_out_n_samples : int
        Number of independent held-out samples used for prediction.
    base_seed : int
        Nonnegative seed from which study random streams are derived.

    Raises
    ------
    TypeError
        If a field has an incompatible type.
    ValueError
        If a dimension or count is invalid, a sweep uses an incompatible numeric
        type, or a group count does not divide the fixed total dimensionality.
    """

    n_samples: Sweep[int] = Sweep(
        1_000,
        (100, 300, 1_000, 3_000, 10_000, 30_000, 100_000),
    )
    observation_dim_per_group: Sweep[int] = Sweep(
        30,
        (3, 5, 10, 20, 30, 50, 100),
    )
    generating_latent_dim: Sweep[int] = Sweep(
        3,
        (1, 2, 3, 5, 10, 20, 30),
    )
    n_groups: Sweep[int] = Sweep(
        2,
        (1, 2, 3, 5, 6, 10, 15, 30),
    )
    signal_to_noise_ratio: Sweep[float] = Sweep(
        1.0,
        (0.03, 0.1, 0.3, 1.0, 3.0, 10.0, 30.0),
    )
    group_count_total_observation_dim: int = 30
    n_repetitions: int = 20
    held_out_n_samples: int = 1_000
    base_seed: int = 42

    def __post_init__(self) -> None:
        integer_sweeps = (
            ("n_samples", self.n_samples),
            ("observation_dim_per_group", self.observation_dim_per_group),
            ("generating_latent_dim", self.generating_latent_dim),
            ("n_groups", self.n_groups),
        )
        for name, sweep in integer_sweeps:
            if not isinstance(sweep, Sweep):
                msg = f"{name} must be a Sweep."
                raise TypeError(msg)
            _validate_positive_integer(name, sweep.default)
            _validate_positive_integer_tuple(f"{name}.values", sweep.values)
        if not isinstance(self.signal_to_noise_ratio, Sweep):
            msg = "signal_to_noise_ratio must be a Sweep."
            raise TypeError(msg)
        _validate_positive_float(
            "signal_to_noise_ratio",
            self.signal_to_noise_ratio.default,
        )
        _validate_positive_float_tuple(
            "signal_to_noise_ratio.values",
            self.signal_to_noise_ratio.values,
        )

        for name in (
            "group_count_total_observation_dim",
            "n_repetitions",
            "held_out_n_samples",
        ):
            _validate_positive_integer(name, getattr(self, name))
        if type(self.base_seed) is not int:
            msg = "base_seed must be an integer."
            raise TypeError(msg)
        if self.base_seed < 0:
            msg = "base_seed must be nonnegative."
            raise ValueError(msg)

        incompatible_group_counts = tuple(
            n_groups
            for n_groups in self.n_groups.values
            if self.group_count_total_observation_dim % n_groups != 0
        )
        if incompatible_group_counts:
            msg = (
                "Every n_groups value must divide "
                "group_count_total_observation_dim exactly."
            )
            raise ValueError(msg)

    def to_dict(self) -> dict[str, object]:
        """Return the JSON-compatible study configuration.

        The run-level base seed is stored separately in the benchmark manifest's
        randomness section.
        """
        return {
            "n_samples": self.n_samples.to_dict(),
            "observation_dim_per_group": self.observation_dim_per_group.to_dict(),
            "generating_latent_dim": self.generating_latent_dim.to_dict(),
            "n_groups": self.n_groups.to_dict(),
            "signal_to_noise_ratio": self.signal_to_noise_ratio.to_dict(),
            "group_count_total_observation_dim": (
                self.group_count_total_observation_dim
            ),
            "n_repetitions": self.n_repetitions,
            "held_out_n_samples": self.held_out_n_samples,
        }


@dataclass(frozen=True, slots=True)
class RecoveryCondition:
    """Describe one concrete condition in the GFA recovery study.

    Parameters
    ----------
    sweep : str
        Factor intentionally varied to produce this condition. Supported values are
        `"n_samples"`, `"observation_dim_per_group"`,
        `"generating_latent_dim"`, `"n_groups"`, and
        `"signal_to_noise_ratio"`.
    value_index : int
        Zero-based position of the condition's value within the selected sweep.
    n_samples : int
        Number of training samples.
    group_dims : tuple of int
        Observation dimensionality of the study's single group.
    generating_latent_dim : int
        Latent dimensionality of the generating model.
    signal_to_noise_ratio : float
        Target SNR of every observation unit.
    """

    sweep: RecoverySweepName
    value_index: int
    n_samples: int
    group_dims: tuple[int, ...]
    generating_latent_dim: int
    signal_to_noise_ratio: float

    def __post_init__(self) -> None:
        if not isinstance(self.sweep, str):
            msg = "sweep must be a string."
            raise TypeError(msg)
        if self.sweep not in RECOVERY_SWEEP_NAMES:
            msg = f"sweep must be one of {RECOVERY_SWEEP_NAMES}."
            raise ValueError(msg)
        if type(self.value_index) is not int:
            msg = "value_index must be an integer."
            raise TypeError(msg)
        if self.value_index < 0:
            msg = "value_index must be nonnegative."
            raise ValueError(msg)
        _validate_positive_integer("n_samples", self.n_samples)
        _validate_positive_integer_tuple("group_dims", self.group_dims)
        if len(set(self.group_dims)) != 1:
            msg = "group_dims must assign equal dimensionality to every group."
            raise ValueError(msg)
        _validate_positive_integer(
            "generating_latent_dim",
            self.generating_latent_dim,
        )
        _validate_positive_float(
            "signal_to_noise_ratio",
            self.signal_to_noise_ratio,
        )

    @property
    def n_groups(self) -> int:
        """Number of observation groups in the condition."""
        return len(self.group_dims)

    @property
    def observation_dim(self) -> int:
        """Total observation dimensionality in the condition."""
        return sum(self.group_dims)

    @property
    def observation_dim_per_group(self) -> int:
        """Observation dimensionality shared by every group."""
        return self.group_dims[0]

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-compatible representation of the condition."""
        return {
            "sweep": self.sweep,
            "value_index": self.value_index,
            "n_samples": self.n_samples,
            "group_dims": list(self.group_dims),
            "generating_latent_dim": self.generating_latent_dim,
            "signal_to_noise_ratio": self.signal_to_noise_ratio,
        }


def recovery_conditions(
    design: RecoveryDesign,
    *,
    sweep: RecoverySweepName,
) -> tuple[RecoveryCondition, ...]:
    """Expand one recovery sweep into complete concrete conditions.

    Parameters
    ----------
    design : RecoveryDesign
        Recovery study to expand.
    sweep : str
        Factor to vary while holding the remaining factors at their defaults.
        Supported values are `"n_samples"`, `"observation_dim_per_group"`,
        `"generating_latent_dim"`, `"n_groups"`, and
        `"signal_to_noise_ratio"`.

    Returns
    -------
    tuple of RecoveryCondition
        Conditions in the order defined by the selected sweep.

    Raises
    ------
    TypeError
        If `design` or `sweep` has an incompatible type.
    ValueError
        If `sweep` is not supported.
    """
    if not isinstance(design, RecoveryDesign):
        msg = "design must be a RecoveryDesign."
        raise TypeError(msg)
    if not isinstance(sweep, str):
        msg = "sweep must be a string."
        raise TypeError(msg)
    if sweep not in RECOVERY_SWEEP_NAMES:
        msg = f"sweep must be one of {RECOVERY_SWEEP_NAMES}."
        raise ValueError(msg)

    selected_sweep = getattr(design, sweep)
    conditions = []
    for value_index, value in enumerate(selected_sweep.values):
        n_samples = value if sweep == "n_samples" else design.n_samples.default
        observation_dim_per_group = (
            value
            if sweep == "observation_dim_per_group"
            else design.observation_dim_per_group.default
        )
        generating_latent_dim = (
            value
            if sweep == "generating_latent_dim"
            else design.generating_latent_dim.default
        )
        n_groups = value if sweep == "n_groups" else design.n_groups.default
        signal_to_noise_ratio = (
            value
            if sweep == "signal_to_noise_ratio"
            else design.signal_to_noise_ratio.default
        )

        if sweep == "n_groups":
            observation_dim_per_group = (
                design.group_count_total_observation_dim // n_groups
            )
        group_dims = (observation_dim_per_group,) * n_groups

        conditions.append(
            RecoveryCondition(
                sweep=sweep,
                value_index=value_index,
                n_samples=n_samples,
                group_dims=group_dims,
                generating_latent_dim=generating_latent_dim,
                signal_to_noise_ratio=signal_to_noise_ratio,
            )
        )
    return tuple(conditions)


@dataclass(frozen=True, slots=True)
class DimensionalityDesign:
    """Describe the factorial GFA dimensionality-recovery study.

    Parameters
    ----------
    n_samples : tuple of int
        Training-sample counts.
    signal_to_noise_ratio : tuple of float
        Target signal-to-noise ratios (SNRs) evaluated at every sample count.
    group_dims : tuple of int
        Observation dimensionality of the study's single group.
    generating_latent_dim : int
        Latent dimensionality of the generating model.
    fitted_latent_dim : int
        Initial latent dimensionality of the deliberately overcomplete fitted model.
    n_repetitions : int
        Number of independent simulation repetitions per condition.
    shared_variance_threshold : float
        Inclusive shared-variance fraction threshold used to select latent
        dimensions. Each generating latent variable must also meet this threshold.
    signal_to_noise_ratio_threshold : float
        Inclusive groupwise signal-to-noise ratio threshold used to select any
        latent dimensions.
    analysis_method : {"posterior_predictive", "posterior_mean"}
        Posterior summary used to calculate loading and noise variance.
    base_seed : int
        Nonnegative seed from which study random streams are derived.
    """

    n_samples: tuple[int, ...] = (100, 300, 1_000, 3_000, 10_000)
    signal_to_noise_ratio: tuple[float, ...] = (0.1, 0.3, 1.0, 3.0, 10.0)
    group_dims: tuple[int, ...] = (50,)
    generating_latent_dim: int = 10
    fitted_latent_dim: int = 20
    n_repetitions: int = 20
    shared_variance_threshold: float = 0.02
    signal_to_noise_ratio_threshold: float = 0.001
    analysis_method: DimensionalityAnalysisMethod = "posterior_predictive"
    base_seed: int = 42

    def __post_init__(self) -> None:
        _validate_positive_integer_tuple("n_samples", self.n_samples)
        _validate_positive_float_tuple(
            "signal_to_noise_ratio",
            self.signal_to_noise_ratio,
        )
        if len(set(self.n_samples)) != len(self.n_samples):
            msg = "n_samples must contain unique values."
            raise ValueError(msg)
        if len(set(self.signal_to_noise_ratio)) != len(self.signal_to_noise_ratio):
            msg = "signal_to_noise_ratio must contain unique values."
            raise ValueError(msg)
        _validate_positive_integer_tuple("group_dims", self.group_dims)
        if len(self.group_dims) != 1:
            msg = "The dimensionality study currently requires one group."
            raise ValueError(msg)
        for name in (
            "generating_latent_dim",
            "fitted_latent_dim",
            "n_repetitions",
        ):
            _validate_positive_integer(name, getattr(self, name))
        if self.fitted_latent_dim <= self.generating_latent_dim:
            msg = "fitted_latent_dim must exceed generating_latent_dim."
            raise ValueError(msg)
        if type(self.shared_variance_threshold) is not float:
            msg = "shared_variance_threshold must be a float."
            raise TypeError(msg)
        if (
            not math.isfinite(self.shared_variance_threshold)
            or not 0 < self.shared_variance_threshold <= 1
        ):
            msg = "shared_variance_threshold must be finite and in (0, 1]."
            raise ValueError(msg)
        if type(self.signal_to_noise_ratio_threshold) is not float:
            msg = "signal_to_noise_ratio_threshold must be a float."
            raise TypeError(msg)
        if (
            not math.isfinite(self.signal_to_noise_ratio_threshold)
            or self.signal_to_noise_ratio_threshold < 0
        ):
            msg = "signal_to_noise_ratio_threshold must be finite and nonnegative."
            raise ValueError(msg)
        if not isinstance(self.analysis_method, str):
            msg = "analysis_method must be a string."
            raise TypeError(msg)
        if self.analysis_method not in ("posterior_predictive", "posterior_mean"):
            msg = (
                "analysis_method must be either 'posterior_predictive' or "
                "'posterior_mean'."
            )
            raise ValueError(msg)
        if type(self.base_seed) is not int:
            msg = "base_seed must be an integer."
            raise TypeError(msg)
        if self.base_seed < 0:
            msg = "base_seed must be nonnegative."
            raise ValueError(msg)

    def to_dict(self) -> dict[str, object]:
        """Return the JSON-compatible study configuration.

        The run-level base seed is stored separately in the benchmark manifest's
        randomness section.
        """
        return {
            "n_samples": list(self.n_samples),
            "signal_to_noise_ratio": list(self.signal_to_noise_ratio),
            "group_dims": list(self.group_dims),
            "generating_latent_dim": self.generating_latent_dim,
            "fitted_latent_dim": self.fitted_latent_dim,
            "n_repetitions": self.n_repetitions,
            "shared_variance_threshold": self.shared_variance_threshold,
            "signal_to_noise_ratio_threshold": (self.signal_to_noise_ratio_threshold),
            "analysis_method": self.analysis_method,
        }


@dataclass(frozen=True, slots=True)
class DimensionalityCondition:
    """Describe one condition in the GFA dimensionality-recovery grid.

    Parameters
    ----------
    sample_count_index : int
        Zero-based position of `n_samples` in its design sequence.
    signal_to_noise_ratio_index : int
        Zero-based position of `signal_to_noise_ratio` in its design sequence.
    n_samples : int
        Number of training samples.
    signal_to_noise_ratio : float
        Target SNR of every observation unit.
    group_dims : tuple of int
        Observation dimensionality of each group.
    generating_latent_dim : int
        Latent dimensionality of the generating model.
    fitted_latent_dim : int
        Initial latent dimensionality of the fitted model.
    """

    sample_count_index: int
    signal_to_noise_ratio_index: int
    n_samples: int
    signal_to_noise_ratio: float
    group_dims: tuple[int, ...]
    generating_latent_dim: int
    fitted_latent_dim: int

    def __post_init__(self) -> None:
        for name in ("sample_count_index", "signal_to_noise_ratio_index"):
            value = getattr(self, name)
            if type(value) is not int:
                msg = f"{name} must be an integer."
                raise TypeError(msg)
            if value < 0:
                msg = f"{name} must be nonnegative."
                raise ValueError(msg)
        _validate_positive_integer("n_samples", self.n_samples)
        _validate_positive_float(
            "signal_to_noise_ratio",
            self.signal_to_noise_ratio,
        )
        _validate_positive_integer_tuple("group_dims", self.group_dims)
        _validate_positive_integer(
            "generating_latent_dim",
            self.generating_latent_dim,
        )
        _validate_positive_integer("fitted_latent_dim", self.fitted_latent_dim)
        if self.fitted_latent_dim <= self.generating_latent_dim:
            msg = "fitted_latent_dim must exceed generating_latent_dim."
            raise ValueError(msg)

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-compatible representation of the condition."""
        return {
            "sample_count_index": self.sample_count_index,
            "signal_to_noise_ratio_index": self.signal_to_noise_ratio_index,
            "n_samples": self.n_samples,
            "signal_to_noise_ratio": self.signal_to_noise_ratio,
            "group_dims": list(self.group_dims),
            "generating_latent_dim": self.generating_latent_dim,
            "fitted_latent_dim": self.fitted_latent_dim,
        }


def dimensionality_conditions(
    design: DimensionalityDesign,
) -> tuple[DimensionalityCondition, ...]:
    """Expand the complete sample-count by SNR dimensionality grid.

    Parameters
    ----------
    design : DimensionalityDesign
        Dimensionality study to expand.

    Returns
    -------
    tuple of DimensionalityCondition
        Conditions ordered first by sample count and then by SNR.

    Raises
    ------
    TypeError
        If `design` has an incompatible type.
    """
    if not isinstance(design, DimensionalityDesign):
        msg = "design must be a DimensionalityDesign."
        raise TypeError(msg)

    return tuple(
        DimensionalityCondition(
            sample_count_index=sample_count_index,
            signal_to_noise_ratio_index=signal_to_noise_ratio_index,
            n_samples=n_samples,
            signal_to_noise_ratio=signal_to_noise_ratio,
            group_dims=design.group_dims,
            generating_latent_dim=design.generating_latent_dim,
            fitted_latent_dim=design.fitted_latent_dim,
        )
        for sample_count_index, n_samples in enumerate(design.n_samples)
        for signal_to_noise_ratio_index, signal_to_noise_ratio in enumerate(
            design.signal_to_noise_ratio
        )
    )
