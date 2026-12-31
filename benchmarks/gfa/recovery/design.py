"""Experimental design for the group factor analysis recovery study."""

from dataclasses import dataclass
from typing import Literal

from benchmarks._common.design import Sweep
from benchmarks._common.validation import (
    validate_positive_finite_float,
    validate_positive_integer,
    validate_positive_integer_tuple,
)

RecoverySweepName = Literal[
    "n_samples",
    "observation_dim_per_group",
    "generating_latent_dim",
    "n_groups",
    "signal_to_noise_ratio",
]

RECOVERY_SWEEP_NAMES: tuple[RecoverySweepName, ...] = (
    "n_samples",
    "observation_dim_per_group",
    "generating_latent_dim",
    "n_groups",
    "signal_to_noise_ratio",
)

# Sweep specifications are immutable and can be shared by default designs.
_N_SAMPLES_SWEEP = Sweep(1_000, (100, 300, 1_000, 3_000, 10_000, 30_000, 100_000))
_OBSERVATION_DIM_PER_GROUP_SWEEP = Sweep(30, (3, 5, 10, 20, 30, 50, 100))
_GENERATING_LATENT_DIM_SWEEP = Sweep(3, (1, 2, 3, 5, 10, 20, 30))
_N_GROUPS_SWEEP = Sweep(2, (1, 2, 3, 5, 6, 10, 15, 30))
_SIGNAL_TO_NOISE_RATIO_SWEEP = Sweep(1.0, (0.03, 0.1, 0.3, 1.0, 3.0, 10.0, 30.0))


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

    n_samples: Sweep[int] = _N_SAMPLES_SWEEP
    observation_dim_per_group: Sweep[int] = _OBSERVATION_DIM_PER_GROUP_SWEEP
    generating_latent_dim: Sweep[int] = _GENERATING_LATENT_DIM_SWEEP
    n_groups: Sweep[int] = _N_GROUPS_SWEEP
    signal_to_noise_ratio: Sweep[float] = _SIGNAL_TO_NOISE_RATIO_SWEEP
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
        # Sweep already checks the values and requires one numeric type.
        for name, sweep in integer_sweeps:
            if not isinstance(sweep, Sweep):
                msg = f"{name} must be a Sweep."
                raise TypeError(msg)
            if type(sweep.default) is not int:
                msg = f"{name} must be an integer."
                raise TypeError(msg)
        if not isinstance(self.signal_to_noise_ratio, Sweep):
            msg = "signal_to_noise_ratio must be a Sweep."
            raise TypeError(msg)
        if type(self.signal_to_noise_ratio.default) is not float:
            msg = "signal_to_noise_ratio must be a float."
            raise TypeError(msg)

        for name in (
            "group_count_total_observation_dim",
            "n_repetitions",
            "held_out_n_samples",
        ):
            validate_positive_integer(name, getattr(self, name))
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
        Number of observed features in each group.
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
        validate_positive_integer("n_samples", self.n_samples)
        validate_positive_integer_tuple("group_dims", self.group_dims)
        if len(set(self.group_dims)) != 1:
            msg = "group_dims must assign equal dimensionality to every group."
            raise ValueError(msg)
        validate_positive_integer(
            "generating_latent_dim",
            self.generating_latent_dim,
        )
        validate_positive_finite_float(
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
