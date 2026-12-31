"""Experimental design for the group factor analysis dimensionality study."""

import math
from dataclasses import dataclass
from typing import Literal

from benchmarks._common.validation import (
    validate_positive_finite_float,
    validate_positive_integer,
    validate_positive_integer_tuple,
)

DimensionalityAnalysisMethod = Literal["posterior_predictive", "posterior_mean"]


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
        validate_positive_integer_tuple("n_samples", self.n_samples)
        ratios = self.signal_to_noise_ratio
        if not isinstance(ratios, tuple) or any(
            type(ratio) is not float for ratio in ratios
        ):
            msg = "signal_to_noise_ratio must be a tuple of floats."
            raise TypeError(msg)
        if not ratios or any(
            not math.isfinite(ratio) or ratio <= 0 for ratio in ratios
        ):
            msg = "signal_to_noise_ratio must contain positive finite values."
            raise ValueError(msg)
        if len(set(self.n_samples)) != len(self.n_samples):
            msg = "n_samples must contain unique values."
            raise ValueError(msg)
        if len(set(ratios)) != len(ratios):
            msg = "signal_to_noise_ratio must contain unique values."
            raise ValueError(msg)
        validate_positive_integer_tuple("group_dims", self.group_dims)
        if len(self.group_dims) != 1:
            msg = "The dimensionality study currently requires one group."
            raise ValueError(msg)
        for name in (
            "generating_latent_dim",
            "fitted_latent_dim",
            "n_repetitions",
        ):
            validate_positive_integer(name, getattr(self, name))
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
        validate_positive_integer("n_samples", self.n_samples)
        validate_positive_finite_float(
            "signal_to_noise_ratio",
            self.signal_to_noise_ratio,
        )
        validate_positive_integer_tuple("group_dims", self.group_dims)
        validate_positive_integer(
            "generating_latent_dim",
            self.generating_latent_dim,
        )
        validate_positive_integer("fitted_latent_dim", self.fitted_latent_dim)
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
