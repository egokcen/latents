"""Analysis utilities for group factor analysis (GFA)."""

import math
from dataclasses import dataclass
from typing import Literal

import torch

from latents.data import GroupLayout
from latents.observation.gaussian import BayesianGaussianObservationPosterior


@dataclass(frozen=True, slots=True, eq=False)
class DimensionalityResult:
    """Store groupwise latent-variable dimensionality analysis.

    Parameters
    ----------
    group_layout : GroupLayout
        Layout of the observation groups represented by the analysis.
    method : {"posterior_predictive", "posterior_mean"}
        Method used to calculate loading and noise variance.
    shared_variance_threshold : float
        Inclusive shared-variance fraction threshold used for significance.
    signal_to_noise_ratio_threshold : float
        Inclusive groupwise signal-to-noise ratio threshold used for significance.
    shared_variance : Tensor of float, shape (n_groups, latent_dim)
        Loading-column squared norms used in the analysis. These either include
        posterior loading uncertainty or use posterior means alone, according to
        the selected analysis method.
    shared_variance_fraction : Tensor of float, shape (n_groups, latent_dim)
        Fraction of groupwise shared variance attributed to each latent variable.
    signal_to_noise_ratio : Tensor of float, shape (n_groups,)
        Groupwise signal-to-noise ratios used for significance classification.
    significant_latent_mask : Tensor of bool, shape (n_groups, latent_dim)
        Groupwise latent-variable significance mask.
    dimension_types : Tensor of bool, shape (n_dimension_types, n_groups)
        Distinct group-membership patterns observed among the latent variables.
    counts : Tensor of int64, shape (n_dimension_types,)
        Number of latent variables assigned to each dimension type.
    shared_variance_fraction_by_type : Tensor, shape (n_dimension_types, n_groups)
        Groupwise shared-variance fractions aggregated across latent variables of
        each dimension type.

    Raises
    ------
    TypeError
        If a field has an incompatible type or tensor dtype.
    ValueError
        If provenance values, field shapes, floating-point dtypes, or devices are
        incompatible.
    """

    group_layout: GroupLayout
    method: Literal["posterior_predictive", "posterior_mean"]
    shared_variance_threshold: float
    signal_to_noise_ratio_threshold: float
    shared_variance: torch.Tensor
    shared_variance_fraction: torch.Tensor
    signal_to_noise_ratio: torch.Tensor
    significant_latent_mask: torch.Tensor
    dimension_types: torch.Tensor
    counts: torch.Tensor
    shared_variance_fraction_by_type: torch.Tensor

    def __post_init__(self) -> None:
        if not isinstance(self.group_layout, GroupLayout):
            msg = "group_layout must be a GroupLayout object."
            raise TypeError(msg)
        if not isinstance(self.method, str):
            msg = "method must be a string."
            raise TypeError(msg)
        if self.method not in ("posterior_predictive", "posterior_mean"):
            msg = "method must be either 'posterior_predictive' or 'posterior_mean'."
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

        floating_fields = (
            ("shared_variance", self.shared_variance),
            ("shared_variance_fraction", self.shared_variance_fraction),
            ("signal_to_noise_ratio", self.signal_to_noise_ratio),
            (
                "shared_variance_fraction_by_type",
                self.shared_variance_fraction_by_type,
            ),
        )
        for name, tensor in floating_fields:
            if not isinstance(tensor, torch.Tensor):
                msg = f"{name} must be a torch.Tensor."
                raise TypeError(msg)
            if not torch.is_floating_point(tensor):
                msg = f"{name} must be a floating-point tensor."
                raise TypeError(msg)

        boolean_fields = (
            ("significant_latent_mask", self.significant_latent_mask),
            ("dimension_types", self.dimension_types),
        )
        for name, tensor in boolean_fields:
            if not isinstance(tensor, torch.Tensor):
                msg = f"{name} must be a torch.Tensor."
                raise TypeError(msg)
            if tensor.dtype != torch.bool:
                msg = f"{name} must have Boolean dtype."
                raise TypeError(msg)

        if not isinstance(self.counts, torch.Tensor):
            msg = "counts must be a torch.Tensor."
            raise TypeError(msg)
        if self.counts.dtype != torch.int64:
            msg = "counts must have torch.int64 dtype."
            raise TypeError(msg)

        if self.shared_variance.ndim != 2 or 0 in self.shared_variance.shape:
            msg = "shared_variance must have shape (n_groups, latent_dim)."
            raise ValueError(msg)
        group_latent_shape = self.shared_variance.shape
        n_groups = group_latent_shape[0]
        if self.group_layout.n_groups != n_groups:
            msg = "group_layout must match the group dimension of the result tensors."
            raise ValueError(msg)
        if self.shared_variance_fraction.shape != group_latent_shape:
            msg = "shared_variance_fraction must match shared_variance in shape."
            raise ValueError(msg)
        if self.significant_latent_mask.shape != group_latent_shape:
            msg = "significant_latent_mask must match shared_variance in shape."
            raise ValueError(msg)
        if self.signal_to_noise_ratio.shape != (n_groups,):
            msg = "signal_to_noise_ratio must have shape (n_groups,)."
            raise ValueError(msg)
        if self.dimension_types.ndim != 2 or self.dimension_types.shape[1] != n_groups:
            msg = "dimension_types must have shape (n_dimension_types, n_groups)."
            raise ValueError(msg)
        n_dimension_types = self.dimension_types.shape[0]
        if n_dimension_types == 0:
            msg = "dimension_types must contain at least one dimension type."
            raise ValueError(msg)
        if self.counts.shape != (n_dimension_types,):
            msg = "counts must have shape (n_dimension_types,)."
            raise ValueError(msg)
        expected_fraction_by_type_shape = (n_dimension_types, n_groups)
        if (
            self.shared_variance_fraction_by_type.shape
            != expected_fraction_by_type_shape
        ):
            msg = (
                "shared_variance_fraction_by_type must have shape "
                "(n_dimension_types, n_groups)."
            )
            raise ValueError(msg)

        reference = self.shared_variance
        for name, tensor in floating_fields[1:]:
            if tensor.dtype != reference.dtype:
                msg = f"{name} and shared_variance must have identical dtypes."
                raise ValueError(msg)
        device_fields = (*floating_fields[1:], *boolean_fields, ("counts", self.counts))
        for name, tensor in device_fields:
            if tensor.device != reference.device:
                msg = f"{name} and shared_variance must be on the same device."
                raise ValueError(msg)


@dataclass(frozen=True, slots=True, eq=False)
class PairwiseDimensionalityResult:
    """Store dimensionality overlap between every pair of observation groups.

    Parameters
    ----------
    group_layout : GroupLayout
        Layout of the observation groups represented by the analysis.
    method : {"posterior_predictive", "posterior_mean"}
        Method used by the source dimensionality analysis.
    shared_variance_threshold : float
        Inclusive shared-variance fraction threshold used for significance.
    signal_to_noise_ratio_threshold : float
        Inclusive groupwise signal-to-noise ratio threshold used for significance.
    pairs : Tensor of int64, shape (n_pairs, 2)
        Unique group-index pairs in lexicographic order.
    group_dimensionality : Tensor of int64, shape (n_groups,)
        Number of significant latent variables in each group.
    shared_dimensionality : Tensor of int64, shape (n_pairs,)
        Number of latent variables significant in both groups of each pair.
    shared_variance_fraction : Tensor of float, shape (n_pairs, 2)
        Fraction of each paired group's shared variance attributed to latent
        variables significant in both groups.

    Notes
    -----
    Pairwise overlap is nonexclusive. A latent variable significant in three or
    more groups contributes to every applicable pair.

    Raises
    ------
    TypeError
        If a field has an incompatible type or tensor dtype.
    ValueError
        If provenance values, field shapes, or devices are incompatible.
    """

    group_layout: GroupLayout
    method: Literal["posterior_predictive", "posterior_mean"]
    shared_variance_threshold: float
    signal_to_noise_ratio_threshold: float
    pairs: torch.Tensor
    group_dimensionality: torch.Tensor
    shared_dimensionality: torch.Tensor
    shared_variance_fraction: torch.Tensor

    def __post_init__(self) -> None:
        if not isinstance(self.group_layout, GroupLayout):
            msg = "group_layout must be a GroupLayout object."
            raise TypeError(msg)
        if self.group_layout.n_groups < 2:
            msg = "Pairwise dimensionality requires at least two groups."
            raise ValueError(msg)
        if not isinstance(self.method, str):
            msg = "method must be a string."
            raise TypeError(msg)
        if self.method not in ("posterior_predictive", "posterior_mean"):
            msg = "method must be either 'posterior_predictive' or 'posterior_mean'."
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

        integer_fields = (
            ("pairs", self.pairs),
            ("group_dimensionality", self.group_dimensionality),
            ("shared_dimensionality", self.shared_dimensionality),
        )
        for name, tensor in integer_fields:
            if not isinstance(tensor, torch.Tensor):
                msg = f"{name} must be a torch.Tensor."
                raise TypeError(msg)
            if tensor.dtype != torch.int64:
                msg = f"{name} must have torch.int64 dtype."
                raise TypeError(msg)
        if not isinstance(self.shared_variance_fraction, torch.Tensor):
            msg = "shared_variance_fraction must be a torch.Tensor."
            raise TypeError(msg)
        if not torch.is_floating_point(self.shared_variance_fraction):
            msg = "shared_variance_fraction must be a floating-point tensor."
            raise TypeError(msg)

        n_groups = self.group_layout.n_groups
        n_pairs = n_groups * (n_groups - 1) // 2
        if self.pairs.shape != (n_pairs, 2):
            msg = "pairs must have shape (n_pairs, 2)."
            raise ValueError(msg)
        if self.group_dimensionality.shape != (n_groups,):
            msg = "group_dimensionality must have shape (n_groups,)."
            raise ValueError(msg)
        if self.shared_dimensionality.shape != (n_pairs,):
            msg = "shared_dimensionality must have shape (n_pairs,)."
            raise ValueError(msg)
        if self.shared_variance_fraction.shape != (n_pairs, 2):
            msg = "shared_variance_fraction must have shape (n_pairs, 2)."
            raise ValueError(msg)

        for name, tensor in integer_fields[1:]:
            if tensor.device != self.pairs.device:
                msg = f"{name} and pairs must be on the same device."
                raise ValueError(msg)
        if self.shared_variance_fraction.device != self.pairs.device:
            msg = "shared_variance_fraction and pairs must be on the same device."
            raise ValueError(msg)


def group_noise_variance(
    posterior: BayesianGaussianObservationPosterior,
    *,
    method: Literal[
        "posterior_predictive",
        "posterior_mean",
    ] = "posterior_predictive",
) -> torch.Tensor:
    """Compute total observation-noise variance within each group.

    Parameters
    ----------
    posterior : BayesianGaussianObservationPosterior
        Fitted posterior for a Gaussian observation model.
    method : {"posterior_predictive", "posterior_mean"}, default "posterior_predictive"
        How observation-noise variance is calculated. `"posterior_predictive"`
        uses the expected reciprocal precision, which includes precision
        uncertainty. `"posterior_mean"` uses the reciprocal of the posterior mean
        precision.

    Returns
    -------
    Tensor of float, shape (n_groups,)
        Sum of the observation-noise variances within each group.

    Raises
    ------
    TypeError
        If `posterior` has an incompatible type or `method` is not a string.
    ValueError
        If `method` is unsupported.
    """
    _validate_posterior_and_method(posterior, method)

    if method == "posterior_predictive":
        observation_noise_variance = posterior.noise_precision.expected_reciprocal
    else:
        observation_noise_variance = posterior.noise_precision.mean.reciprocal()

    return torch.stack(
        tuple(
            observation_noise_variance[group_slice].sum()
            for group_slice in posterior.group_layout.slices
        )
    )


def signal_to_noise_ratio(
    posterior: BayesianGaussianObservationPosterior,
    *,
    method: Literal[
        "posterior_predictive",
        "posterior_mean",
    ] = "posterior_predictive",
) -> torch.Tensor:
    """Compute the signal-to-noise ratio for each observation group.

    Parameters
    ----------
    posterior : BayesianGaussianObservationPosterior
        Fitted posterior for a Gaussian observation model.
    method : {"posterior_predictive", "posterior_mean"}, default "posterior_predictive"
        How signal and noise variance are calculated. `"posterior_predictive"`
        uses expected loading energy and expected noise variance, including
        parameter uncertainty. `"posterior_mean"` uses squared posterior-mean
        loading energy and the reciprocal posterior-mean precision.

    Returns
    -------
    Tensor of float, shape (n_groups,)
        Ratio of total shared signal variance to total observation-noise variance
        within each group.

    Raises
    ------
    TypeError
        If `posterior` has an incompatible type or `method` is not a string.
    ValueError
        If `method` is unsupported.
    """
    noise_variance = group_noise_variance(posterior, method=method)

    if method == "posterior_predictive":
        shared_variance = posterior.loading.expected_column_squared_norm
    else:
        shared_variance = posterior.loading.posterior_mean_column_squared_norm

    # shared_variance: (n_groups, latent_dim) -> signal_variance: (n_groups,)
    signal_variance = shared_variance.sum(dim=-1)
    return signal_variance / noise_variance


def shared_variance_fraction(shared_variance: torch.Tensor) -> torch.Tensor:
    """Normalize shared variance across latent variables within each group.

    Parameters
    ----------
    shared_variance : Tensor of float, shape (n_groups, latent_dim)
        Nonnegative shared variance attributed to each latent variable. This can
        be computed from either expected loading-column squared norms or loading
        posterior-mean column squared norms.

    Returns
    -------
    Tensor of float, shape (n_groups, latent_dim)
        Fraction of each group's shared variance attributed to each latent
        variable. A group with zero total shared variance receives all zeros.

    Raises
    ------
    TypeError
        If `shared_variance` is not a floating-point tensor.
    ValueError
        If `shared_variance` is not a nonempty matrix.
    """
    if not isinstance(shared_variance, torch.Tensor):
        msg = "shared_variance must be a torch.Tensor."
        raise TypeError(msg)
    if not torch.is_floating_point(shared_variance):
        msg = "shared_variance must be a floating-point tensor."
        raise TypeError(msg)
    if shared_variance.ndim != 2 or 0 in shared_variance.shape:
        msg = "shared_variance must have shape (n_groups, latent_dim)."
        raise ValueError(msg)

    # total: (n_groups, 1), broadcast across latent_dim during normalization.
    total = shared_variance.sum(dim=-1, keepdim=True)
    positive_total = total > 0
    safe_total = torch.where(positive_total, total, torch.ones_like(total))
    fraction = shared_variance / safe_total
    return torch.where(positive_total, fraction, torch.zeros_like(fraction))


def total_variance_fraction(
    shared_variance: torch.Tensor,
    group_noise_variance: torch.Tensor,
) -> torch.Tensor:
    """Normalize latent-variable variance by total group variance.

    Parameters
    ----------
    shared_variance : Tensor of float, shape (n_groups, latent_dim)
        Nonnegative shared variance attributed to each latent variable.
    group_noise_variance : Tensor of float, shape (n_groups,)
        Nonnegative total observation-noise variance within each group. Pair
        expected loading energy with expected noise variance. Pair squared
        posterior-mean loading energy with noise variance computed as the
        reciprocal of the posterior mean precision.

    Returns
    -------
    Tensor of float, shape (n_groups, latent_dim)
        Fraction of total shared-plus-noise variance attributed to each latent
        variable. A group with zero total variance receives all zeros.

    Raises
    ------
    TypeError
        If either input is not a floating-point tensor.
    ValueError
        If input shapes, dtypes, or devices are incompatible.
    """
    if not isinstance(shared_variance, torch.Tensor):
        msg = "shared_variance must be a torch.Tensor."
        raise TypeError(msg)
    if not torch.is_floating_point(shared_variance):
        msg = "shared_variance must be a floating-point tensor."
        raise TypeError(msg)
    if shared_variance.ndim != 2 or 0 in shared_variance.shape:
        msg = "shared_variance must have shape (n_groups, latent_dim)."
        raise ValueError(msg)

    if not isinstance(group_noise_variance, torch.Tensor):
        msg = "group_noise_variance must be a torch.Tensor."
        raise TypeError(msg)
    if not torch.is_floating_point(group_noise_variance):
        msg = "group_noise_variance must be a floating-point tensor."
        raise TypeError(msg)
    expected_noise_shape = (shared_variance.shape[0],)
    if group_noise_variance.shape != expected_noise_shape:
        msg = "group_noise_variance must have shape (n_groups,)."
        raise ValueError(msg)
    if group_noise_variance.dtype != shared_variance.dtype:
        msg = "shared_variance and group_noise_variance must have identical dtypes."
        raise ValueError(msg)
    if group_noise_variance.device != shared_variance.device:
        msg = "shared_variance and group_noise_variance must be on the same device."
        raise ValueError(msg)

    # (n_groups,) -> (n_groups, 1), then broadcast across latent_dim.
    total_variance = shared_variance.sum(
        dim=-1,
        keepdim=True,
    ) + group_noise_variance.unsqueeze(-1)
    positive_total = total_variance > 0
    safe_total = torch.where(
        positive_total,
        total_variance,
        torch.ones_like(total_variance),
    )
    fraction = shared_variance / safe_total
    return torch.where(positive_total, fraction, torch.zeros_like(fraction))


def analyze_dimensionality(
    posterior: BayesianGaussianObservationPosterior,
    *,
    shared_variance_threshold: float = 0.02,
    signal_to_noise_ratio_threshold: float = 0.001,
    method: Literal[
        "posterior_predictive",
        "posterior_mean",
    ] = "posterior_predictive",
) -> DimensionalityResult:
    """Analyze groupwise latent-variable relevance and dimensionality.

    Parameters
    ----------
    posterior : BayesianGaussianObservationPosterior
        Fitted posterior for a Gaussian observation model.
    shared_variance_threshold : float, default 0.02
        Minimum fraction of groupwise shared variance required for significance.
        Values equal to the threshold are significant.
    signal_to_noise_ratio_threshold : float, default 0.001
        Minimum groupwise signal-to-noise ratio required for any latent variable
        in that group to be significant. Values equal to the threshold pass.
    method : {"posterior_predictive", "posterior_mean"}, default "posterior_predictive"
        How loading and noise uncertainty are handled throughout the analysis.
        `"posterior_predictive"` uses expected loading energy and expected noise
        variance. `"posterior_mean"` uses squared posterior-mean loading energy
        and the reciprocal posterior-mean precision.

    Returns
    -------
    DimensionalityResult
        Groupwise relevance statistics and the dimension types observed among the
        fitted latent variables.

    Raises
    ------
    TypeError
        If an input has an incompatible type.
    ValueError
        If a threshold or `method` is invalid.

    Notes
    -----
    Dimension types are inferred from the thresholded significance mask, so this
    classification is not differentiable. Continuous statistics in the returned
    result retain their autograd connections.
    """
    _validate_posterior_and_method(posterior, method)
    if type(signal_to_noise_ratio_threshold) is not float:
        msg = "signal_to_noise_ratio_threshold must be a float."
        raise TypeError(msg)
    if (
        not math.isfinite(signal_to_noise_ratio_threshold)
        or signal_to_noise_ratio_threshold < 0
    ):
        msg = "signal_to_noise_ratio_threshold must be finite and nonnegative."
        raise ValueError(msg)

    if method == "posterior_predictive":
        shared_variance = posterior.loading.expected_column_squared_norm
    else:
        shared_variance = posterior.loading.posterior_mean_column_squared_norm
    fraction = shared_variance_fraction(shared_variance)
    ratio = signal_to_noise_ratio(posterior, method=method)
    significance_mask = significant_latent_mask(
        fraction,
        threshold=shared_variance_threshold,
    )
    # ratio: (n_groups,) -> (n_groups, 1), broadcast across latent_dim.
    significance_mask = significance_mask & (
        ratio >= signal_to_noise_ratio_threshold
    ).unsqueeze(-1)

    # Transposition turns each latent's groupwise significance pattern into one
    # row. ``torch.unique`` keeps only patterns present in the fitted model.
    # ``type_indices[j]`` identifies the dimension-type row for latent j, while
    # ``counts`` records how many latent variables have each pattern.
    # significance_mask.T: (latent_dim, n_groups)
    dimension_types, type_indices, counts = torch.unique(
        significance_mask.T,
        dim=0,
        return_inverse=True,
        return_counts=True,
    )

    # Each row of fraction.T contains one latent variable's variance fractions
    # across groups. ``index_add`` sums rows assigned to the same dimension type.
    # fraction.T: (latent_dim, n_groups) -> (n_dimension_types, n_groups)
    fraction_by_type = fraction.new_zeros(
        dimension_types.shape[0],
        posterior.group_layout.n_groups,
    ).index_add(0, type_indices, fraction.T)

    return DimensionalityResult(
        group_layout=posterior.group_layout,
        method=method,
        shared_variance_threshold=shared_variance_threshold,
        signal_to_noise_ratio_threshold=signal_to_noise_ratio_threshold,
        shared_variance=shared_variance,
        shared_variance_fraction=fraction,
        signal_to_noise_ratio=ratio,
        significant_latent_mask=significance_mask,
        dimension_types=dimension_types,
        counts=counts,
        shared_variance_fraction_by_type=fraction_by_type,
    )


def analyze_pairwise_dimensionality(
    dimensionality: DimensionalityResult,
) -> PairwiseDimensionalityResult:
    """Analyze nonexclusive dimensionality overlap between every group pair.

    Parameters
    ----------
    dimensionality : DimensionalityResult
        Completed groupwise dimensionality analysis.

    Returns
    -------
    PairwiseDimensionalityResult
        Group totals, pairwise overlaps, and pair-specific shared-variance
        fractions for all unique group pairs.

    Raises
    ------
    TypeError
        If `dimensionality` is not a `DimensionalityResult`.
    ValueError
        If the analysis contains fewer than two groups.

    Notes
    -----
    A latent variable contributes to a pair whenever it is significant in both
    groups. Significance in additional groups does not exclude it from the pair.
    """
    if not isinstance(dimensionality, DimensionalityResult):
        msg = "dimensionality must be a DimensionalityResult."
        raise TypeError(msg)
    if dimensionality.group_layout.n_groups < 2:
        msg = "Pairwise dimensionality requires at least two groups."
        raise ValueError(msg)

    significant_mask = dimensionality.significant_latent_mask
    n_groups = dimensionality.group_layout.n_groups
    pairs = torch.combinations(
        torch.arange(n_groups, device=significant_mask.device),
        r=2,
    )
    group_dimensionality = significant_mask.sum(dim=-1)

    # pairs: (n_pairs, 2) indexes group rows. Pair masks retain latents that are
    # significant in both groups, including latents shared with further groups.
    pair_mask = significant_mask[pairs[:, 0]] & significant_mask[pairs[:, 1]]
    shared_dimensionality = pair_mask.sum(dim=-1)

    fraction = dimensionality.shared_variance_fraction
    # (n_pairs, latent_dim) * (n_pairs, latent_dim) -> (n_pairs,). The two
    # columns preserve each group's normalization of the same shared latents.
    shared_variance_fraction = torch.stack(
        (
            (fraction[pairs[:, 0]] * pair_mask).sum(dim=-1),
            (fraction[pairs[:, 1]] * pair_mask).sum(dim=-1),
        ),
        dim=-1,
    )

    return PairwiseDimensionalityResult(
        group_layout=dimensionality.group_layout,
        method=dimensionality.method,
        shared_variance_threshold=dimensionality.shared_variance_threshold,
        signal_to_noise_ratio_threshold=(
            dimensionality.signal_to_noise_ratio_threshold
        ),
        pairs=pairs,
        group_dimensionality=group_dimensionality,
        shared_dimensionality=shared_dimensionality,
        shared_variance_fraction=shared_variance_fraction,
    )


def significant_latent_mask(
    shared_variance_fraction: torch.Tensor,
    *,
    threshold: float = 0.02,
) -> torch.Tensor:
    """Identify latent variables that explain sufficient shared variance.

    Parameters
    ----------
    shared_variance_fraction : Tensor of float, shape (n_groups, latent_dim)
        Fraction of groupwise shared variance attributed to each latent variable.
    threshold : float, default 0.02
        Minimum fraction required for significance. Values equal to the threshold
        are significant.

    Returns
    -------
    Tensor of bool, shape (n_groups, latent_dim)
        Groupwise latent-variable significance mask.

    Raises
    ------
    TypeError
        If `shared_variance_fraction` is not a floating-point tensor or `threshold`
        is not a float.
    ValueError
        If `shared_variance_fraction` is not a nonempty matrix or `threshold` is not
        finite or lies outside the interval `(0, 1]`.
    """
    if not isinstance(shared_variance_fraction, torch.Tensor):
        msg = "shared_variance_fraction must be a torch.Tensor."
        raise TypeError(msg)
    if not torch.is_floating_point(shared_variance_fraction):
        msg = "shared_variance_fraction must be a floating-point tensor."
        raise TypeError(msg)
    if shared_variance_fraction.ndim != 2 or 0 in shared_variance_fraction.shape:
        msg = "shared_variance_fraction must have shape (n_groups, latent_dim)."
        raise ValueError(msg)
    if type(threshold) is not float:
        msg = "threshold must be a float."
        raise TypeError(msg)
    if not math.isfinite(threshold) or not 0 < threshold <= 1:
        msg = "threshold must be finite and in the interval (0, 1]."
        raise ValueError(msg)

    return shared_variance_fraction >= threshold


def _validate_posterior_and_method(
    posterior: BayesianGaussianObservationPosterior,
    method: object,
) -> None:
    """Validate inputs shared by posterior-based analysis functions."""
    if not isinstance(posterior, BayesianGaussianObservationPosterior):
        msg = "posterior must be a BayesianGaussianObservationPosterior object."
        raise TypeError(msg)
    if not isinstance(method, str):
        msg = "method must be a string."
        raise TypeError(msg)
    if method not in ("posterior_predictive", "posterior_mean"):
        msg = "method must be either 'posterior_predictive' or 'posterior_mean'."
        raise ValueError(msg)
