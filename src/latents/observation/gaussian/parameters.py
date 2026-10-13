"""Concrete parameters for Gaussian observation models."""

import math
from dataclasses import dataclass

import torch

from latents.data import GroupLayout


@dataclass(frozen=True, slots=True, eq=False)
class GaussianObservationParams:
    """Represent concrete parameters of a linear Gaussian observation model.

    Parameters
    ----------
    loading : Tensor of float, shape `(*batch_shape, observation_dim, latent_dim)`
        Loading matrix mapping latent variables into observation space.
    offset : Tensor of float, shape `(*batch_shape, observation_dim)`
        Observation offset.
    noise_precision : Tensor of float, shape `(*batch_shape, observation_dim)`
        Independent observation-noise precisions. Values must be positive and
        finite.

    Raises
    ------
    TypeError
        If any parameter is not a floating-point tensor.
    ValueError
        If parameter dimensions, dtypes, or devices are incompatible.

    Notes
    -----
    All three tensors have the same exact `batch_shape`. Each batch position
    represents one concrete parameter realization. An empty `batch_shape`
    represents a single parameter set.

    The constructor assumes that tensor values are finite and noise precisions are
    positive. Parameter-producing code is responsible for preserving those
    mathematical constraints without adding accelerator synchronization during
    construction.

    Examples
    --------
    >>> import torch
    >>> from latents.observation.gaussian import GaussianObservationParams
    >>> params = GaussianObservationParams(
    ...     loading=torch.zeros(5, 2),
    ...     offset=torch.zeros(5),
    ...     noise_precision=torch.ones(5),
    ... )
    >>> params.observation_dim, params.latent_dim
    (5, 2)
    """

    loading: torch.Tensor
    offset: torch.Tensor
    noise_precision: torch.Tensor

    def __post_init__(self) -> None:
        parameters = (
            ("loading", self.loading),
            ("offset", self.offset),
            ("noise_precision", self.noise_precision),
        )
        for name, tensor in parameters:
            if not isinstance(tensor, torch.Tensor):
                msg = f"{name} must be a torch.Tensor."
                raise TypeError(msg)
            if not torch.is_floating_point(tensor):
                msg = f"{name} must be a floating-point tensor."
                raise TypeError(msg)

        if self.loading.ndim < 2:
            msg = "loading must have shape (*batch_shape, observation_dim, latent_dim)."
            raise ValueError(msg)
        if self.offset.ndim < 1:
            msg = "offset must have shape (*batch_shape, observation_dim)."
            raise ValueError(msg)
        if self.noise_precision.ndim < 1:
            msg = "noise_precision must have shape (*batch_shape, observation_dim)."
            raise ValueError(msg)
        if self.loading.shape[-2] == 0 or self.loading.shape[-1] == 0:
            msg = "loading dimensions must be positive."
            raise ValueError(msg)

        if self.offset.shape[:-1] != self.batch_shape:
            msg = "offset and loading must have identical batch shapes."
            raise ValueError(msg)
        if self.noise_precision.shape[:-1] != self.batch_shape:
            msg = "noise_precision and loading must have identical batch shapes."
            raise ValueError(msg)
        if self.offset.shape[-1] != self.observation_dim:
            msg = "offset and loading must have the same observation dimension."
            raise ValueError(msg)
        if self.noise_precision.shape[-1] != self.observation_dim:
            msg = (
                "noise_precision and loading must have the same observation dimension."
            )
            raise ValueError(msg)

        for name, tensor in parameters[1:]:
            if tensor.dtype != self.loading.dtype:
                msg = f"{name} and loading must have identical dtypes."
                raise ValueError(msg)
            if tensor.device != self.loading.device:
                msg = f"{name} and loading must be on the same device."
                raise ValueError(msg)

    @property
    def observation_dim(self) -> int:
        """Dimensionality of the observation space."""
        return self.loading.shape[-2]

    @property
    def latent_dim(self) -> int:
        """Dimensionality of the latent space."""
        return self.loading.shape[-1]

    @property
    def batch_shape(self) -> torch.Size:
        """Leading dimensions indexing concrete parameter realizations."""
        return self.loading.shape[:-2]


@dataclass(frozen=True, slots=True, eq=False)
class BayesianGaussianObservationSample:
    """Represent sampled parameters of a Bayesian Gaussian observation model.

    Parameters
    ----------
    group_layout : GroupLayout
        Contiguous observation-group layout.
    params : GaussianObservationParams
        Concrete loading, offset, and noise-precision values. Its batch
        dimensions index independent parameter draws.
    ard : Tensor of float, shape `(*batch_shape, n_groups, latent_dim)`
        Sampled automatic relevance determination (ARD) parameters.
    loading_mask : Tensor of bool, shape (n_groups, latent_dim)
        Exact loading-block activity mask. `True` denotes an active block.

    Raises
    ------
    TypeError
        If a field has an incompatible type.
    ValueError
        If the parameter dimensions, dtypes, or devices are incompatible.

    Notes
    -----
    Inactive loading entries are replaced with zero. Inactive ARD entries are
    replaced with finite unit placeholders because no ARD random variable is
    associated with a structurally absent loading block. The loading mask remains
    the authority for interpreting these entries.
    """

    group_layout: GroupLayout
    params: GaussianObservationParams
    ard: torch.Tensor
    loading_mask: torch.Tensor

    def __post_init__(self) -> None:
        if not isinstance(self.group_layout, GroupLayout):
            msg = "group_layout must be a GroupLayout object."
            raise TypeError(msg)
        if not isinstance(self.params, GaussianObservationParams):
            msg = "params must be a GaussianObservationParams object."
            raise TypeError(msg)
        if not isinstance(self.ard, torch.Tensor):
            msg = "ard must be a torch.Tensor."
            raise TypeError(msg)
        if not torch.is_floating_point(self.ard):
            msg = "ard must be a floating-point tensor."
            raise TypeError(msg)
        if not isinstance(self.loading_mask, torch.Tensor):
            msg = "loading_mask must be a torch.Tensor."
            raise TypeError(msg)
        if self.loading_mask.dtype != torch.bool:
            msg = "loading_mask must have Boolean dtype."
            raise TypeError(msg)

        if self.params.observation_dim != self.group_layout.dim:
            msg = "params and group_layout must have the same observation dimension."
            raise ValueError(msg)
        expected_ard_shape = (
            *self.params.batch_shape,
            self.group_layout.n_groups,
            self.params.latent_dim,
        )
        if self.ard.shape != expected_ard_shape:
            msg = "ard must have shape (*batch_shape, n_groups, latent_dim)."
            raise ValueError(msg)
        expected_mask_shape = (self.group_layout.n_groups, self.params.latent_dim)
        if self.loading_mask.shape != expected_mask_shape:
            msg = "loading_mask must have shape (n_groups, latent_dim)."
            raise ValueError(msg)
        if self.ard.dtype != self.params.loading.dtype:
            msg = "ard and params must have identical dtypes."
            raise ValueError(msg)
        if self.ard.device != self.params.loading.device:
            msg = "ard and params must be on the same device."
            raise ValueError(msg)
        if self.loading_mask.device != self.params.loading.device:
            msg = "loading_mask and params must be on the same device."
            raise ValueError(msg)

        parameter_batch_singletons = (1,) * len(self.params.batch_shape)
        # Expand the groupwise structural mask to the observation rows governed
        # by each group, then broadcast it across independent parameter draws.
        # loading_mask: (n_groups, latent_dim)
        #     -> observation_mask: (*batch_shape, observation_dim, latent_dim)
        observation_mask = self.observation_loading_mask.reshape(
            *parameter_batch_singletons,
            self.observation_dim,
            self.latent_dim,
        )
        masked_params = GaussianObservationParams(
            loading=torch.where(
                observation_mask,
                self.params.loading,
                torch.zeros_like(self.params.loading),
            ),
            offset=self.params.offset,
            noise_precision=self.params.noise_precision,
        )

        # ARD has group rather than observation rows, but shares the leading
        # parameter batch dimensions with the concrete likelihood parameters.
        # loading_mask: (n_groups, latent_dim)
        #     -> ard_mask: (*batch_shape, n_groups, latent_dim)
        ard_mask = self.loading_mask.reshape(
            *parameter_batch_singletons,
            self.group_layout.n_groups,
            self.latent_dim,
        )
        masked_ard = torch.where(ard_mask, self.ard, torch.ones_like(self.ard))

        # Frozen dataclasses require object.__setattr__ while normalizing fields
        # during construction.
        object.__setattr__(self, "params", masked_params)
        object.__setattr__(self, "ard", masked_ard)

    @property
    def observation_dim(self) -> int:
        """Dimensionality of the observation space."""
        return self.params.observation_dim

    @property
    def latent_dim(self) -> int:
        """Dimensionality of the latent space."""
        return self.params.latent_dim

    @property
    def batch_shape(self) -> torch.Size:
        """Leading dimensions indexing independent parameter draws."""
        return self.params.batch_shape

    @property
    def observation_loading_mask(self) -> torch.Tensor:
        """Loading activity mask expanded across observation dimensions."""
        group_masks = (
            self.loading_mask[group_index].expand(group_dim, -1)
            for group_index, group_dim in enumerate(self.group_layout.dims)
        )
        return torch.cat(tuple(group_masks), dim=0)


def adjust_signal_to_noise_ratio(
    sample: BayesianGaussianObservationSample,
    target: float | torch.Tensor,
) -> BayesianGaussianObservationSample:
    """Adjust precisions to reach groupwise signal-to-noise ratio targets.

    Parameters
    ----------
    sample : BayesianGaussianObservationSample
        Concrete Bayesian observation parameters to adjust.
    target : float or Tensor of float
        Positive target signal-to-noise ratios. A scalar applies to every group
        and parameter draw. A tensor may have shape `()`, `(n_groups,)`, or
        `(*batch_shape, n_groups)`.

    Returns
    -------
    BayesianGaussianObservationSample
        New parameter sample with adjusted observation-noise precisions. All
        other values are unchanged.

    Raises
    ------
    TypeError
        If `sample` or `target` has an incompatible type.
    ValueError
        If a Python float signal-to-noise ratio is not positive and finite, or
        if a tensor signal-to-noise ratio has an incompatible shape, dtype, or
        device.

    Notes
    -----
    The signal-to-noise ratio for a group is the sum of squared loading values
    divided by the sum of the observation-noise variances. Rescaling all
    precisions in a group by one factor preserves their relative values.

    Tensor signal-to-noise ratio values and loading energies are assumed to be
    positive and finite. This avoids accelerator synchronization during
    validation. The returned precisions preserve autograd connectivity to the
    original loadings, precisions, and tensor signal-to-noise ratio.
    """
    if not isinstance(sample, BayesianGaussianObservationSample):
        msg = "sample must be a BayesianGaussianObservationSample object."
        raise TypeError(msg)

    if type(target) is float:
        if not math.isfinite(target) or target <= 0:
            msg = "target must be positive and finite."
            raise ValueError(msg)
        target_tensor = sample.params.loading.new_tensor(target)
    elif isinstance(target, torch.Tensor):
        if not torch.is_floating_point(target):
            msg = "target must be a floating-point tensor."
            raise TypeError(msg)
        allowed_shapes = {
            torch.Size(),
            torch.Size((sample.group_layout.n_groups,)),
            torch.Size((*sample.batch_shape, sample.group_layout.n_groups)),
        }
        if target.shape not in allowed_shapes:
            msg = "target must have shape (), (n_groups,), or (*batch_shape, n_groups)."
            raise ValueError(msg)
        if target.dtype != sample.params.loading.dtype:
            msg = "target and sample must have identical dtypes."
            raise ValueError(msg)
        if target.device != sample.params.loading.device:
            msg = "target and sample must be on the same device."
            raise ValueError(msg)
        target_tensor = target
    else:
        msg = "target must be a float or torch.Tensor."
        raise TypeError(msg)

    # Group-dependent slices prevent one group's loadings or noise variances from
    # affecting another group. Parameter-draw dimensions remain fully batched.
    # Each result: (*batch_shape,) -> stacked: (*batch_shape, n_groups)
    signal_energy = torch.stack(
        tuple(
            sample.params.loading[..., group_slice, :].square().sum(dim=(-2, -1))
            for group_slice in sample.group_layout.slices
        ),
        dim=-1,
    )
    noise_variance = torch.stack(
        tuple(
            sample.params.noise_precision[..., group_slice].reciprocal().sum(dim=-1)
            for group_slice in sample.group_layout.slices
        ),
        dim=-1,
    )
    group_scale = noise_variance * target_tensor / signal_energy

    # Expand each group multiplier over the observation dimensions belonging to
    # that group: (*batch_shape, n_groups) -> (*batch_shape, observation_dim).
    observation_scale = torch.cat(
        tuple(
            group_scale[..., group_index : group_index + 1].expand(
                *sample.batch_shape,
                group_dim,
            )
            for group_index, group_dim in enumerate(sample.group_layout.dims)
        ),
        dim=-1,
    )
    adjusted_params = GaussianObservationParams(
        loading=sample.params.loading,
        offset=sample.params.offset,
        noise_precision=sample.params.noise_precision * observation_scale,
    )
    return BayesianGaussianObservationSample(
        group_layout=sample.group_layout,
        params=adjusted_params,
        ard=sample.ard,
        loading_mask=sample.loading_mask,
    )
