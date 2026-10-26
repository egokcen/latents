"""Posterior distributions for Gaussian observation models."""

from dataclasses import dataclass

import torch

from latents.data import GroupLayout
from latents.distributions import DiagonalGaussianPosterior, GammaPosterior
from latents.observation.gaussian.parameters import (
    BayesianGaussianObservationSample,
    GaussianObservationParams,
)


@dataclass(frozen=True, slots=True, eq=False)
class GaussianLoadingPosterior:
    """Represent the posterior over a grouped loading matrix.

    Each row of the loading matrix is an independent Gaussian random vector.
    Structural masks restrict which latent variables participate in each group.

    Parameters
    ----------
    group_layout : GroupLayout
        Contiguous observation-group layout.
    mean : Tensor of float, shape (observation_dim, latent_dim)
        Posterior loading means. Entries in inactive loading blocks are replaced
        with zero.
    covariance_factor : Tensor of float, shape (observation_dim, latent_dim, latent_dim)
        Lower-triangular square-root factors of the row-wise loading covariances.
        Rows and columns associated with inactive loading blocks are replaced
        with zero.
    loading_mask : Tensor of bool, shape (n_groups, latent_dim)
        Exact loading-block activity mask. `True` denotes an active block.

    Raises
    ------
    TypeError
        If `group_layout` or a tensor parameter has an incompatible type.
    ValueError
        If parameter shapes, dtypes, or devices are incompatible.

    Notes
    -----
    The constructor assumes that active covariance subspaces have finite,
    lower-triangular factors with positive diagonals. Applying a structural mask
    can produce a positive-semidefinite covariance with a singular factor. Such a
    factor is not a valid `scale_tril` argument for
    :class:`torch.distributions.MultivariateNormal`.

    Inactive input values may be finite placeholders. Masking removes their value
    and gradient contributions from the posterior.
    """

    group_layout: GroupLayout
    mean: torch.Tensor
    covariance_factor: torch.Tensor
    loading_mask: torch.Tensor

    def __post_init__(self) -> None:
        if not isinstance(self.group_layout, GroupLayout):
            msg = "group_layout must be a GroupLayout object."
            raise TypeError(msg)

        for name, tensor in (
            ("mean", self.mean),
            ("covariance_factor", self.covariance_factor),
        ):
            if not isinstance(tensor, torch.Tensor):
                msg = f"{name} must be a torch.Tensor."
                raise TypeError(msg)
            if not torch.is_floating_point(tensor):
                msg = f"{name} must be a floating-point tensor."
                raise TypeError(msg)

        if not isinstance(self.loading_mask, torch.Tensor):
            msg = "loading_mask must be a torch.Tensor."
            raise TypeError(msg)
        if self.loading_mask.dtype != torch.bool:
            msg = "loading_mask must have Boolean dtype."
            raise TypeError(msg)

        if self.mean.ndim != 2 or self.mean.shape[0] != self.group_layout.dim:
            msg = "mean must have shape (observation_dim, latent_dim)."
            raise ValueError(msg)
        if self.mean.shape[1] == 0:
            msg = "mean must contain at least one latent dimension."
            raise ValueError(msg)

        expected_factor_shape = (
            self.observation_dim,
            self.latent_dim,
            self.latent_dim,
        )
        if self.covariance_factor.shape != expected_factor_shape:
            msg = (
                "covariance_factor must have shape "
                "(observation_dim, latent_dim, latent_dim)."
            )
            raise ValueError(msg)

        expected_mask_shape = (self.group_layout.n_groups, self.latent_dim)
        if self.loading_mask.shape != expected_mask_shape:
            msg = "loading_mask must have shape (n_groups, latent_dim)."
            raise ValueError(msg)

        if self.covariance_factor.dtype != self.mean.dtype:
            msg = "covariance_factor and mean must have identical dtypes."
            raise ValueError(msg)
        if self.covariance_factor.device != self.mean.device:
            msg = "covariance_factor and mean must be on the same device."
            raise ValueError(msg)
        if self.loading_mask.device != self.mean.device:
            msg = "loading_mask and mean must be on the same device."
            raise ValueError(msg)

        observation_loading_mask = self.observation_loading_mask
        # Mask both latent axes so an inactive variable contributes neither a
        # covariance row nor a covariance column.
        # (observation_dim, latent_dim) -> (observation_dim, latent_dim, latent_dim)
        factor_mask = observation_loading_mask.unsqueeze(
            -1
        ) & observation_loading_mask.unsqueeze(-2)

        # The constant zero branches make inactive values and their gradients exact
        # zeros while preserving the graph for active entries.
        object.__setattr__(
            self,
            "mean",
            torch.where(
                observation_loading_mask, self.mean, torch.zeros_like(self.mean)
            ),
        )
        object.__setattr__(
            self,
            "covariance_factor",
            torch.where(
                factor_mask,
                self.covariance_factor,
                torch.zeros_like(self.covariance_factor),
            ),
        )

    @property
    def observation_dim(self) -> int:
        """Dimensionality of the observation space."""
        return self.group_layout.dim

    @property
    def latent_dim(self) -> int:
        """Dimensionality of the latent space."""
        return self.mean.shape[1]

    @property
    def observation_loading_mask(self) -> torch.Tensor:
        """Loading activity mask expanded across observation dimensions."""
        # Repeat each group mask for every observation row belonging to that group.
        # (n_groups, latent_dim) -> (observation_dim, latent_dim)
        group_masks = (
            self.loading_mask[group_index].expand(group_dim, -1)
            for group_index, group_dim in enumerate(self.group_layout.dims)
        )
        return torch.cat(tuple(group_masks), dim=0)

    @property
    def covariance(self) -> torch.Tensor:
        """Posterior covariance matrix for each loading row."""
        # Batched matrix product over observation rows:
        # (observation_dim, latent_dim, latent_dim) -> same shape
        return self.covariance_factor @ self.covariance_factor.mT

    @property
    def second_moment(self) -> torch.Tensor:
        """Expected outer product for each loading row."""
        # (observation_dim, latent_dim) -> (observation_dim, latent_dim, latent_dim)
        mean_outer_product = self.mean.unsqueeze(-1) * self.mean.unsqueeze(-2)
        return self.covariance + mean_outer_product

    def sample(
        self,
        sample_shape: torch.Size | tuple[int, ...] | list[int] = (),
        *,
        generator: torch.Generator | None = None,
    ) -> torch.Tensor:
        """Draw loading matrices without tracking gradients.

        Parameters
        ----------
        sample_shape : torch.Size or sequence of int, optional
            Leading dimensions of independent draws.
        generator : torch.Generator, optional
            Random-number generator used to draw the samples. Its device must
            match the posterior parameter device.

        Returns
        -------
        Tensor of float, shape `(*sample_shape, observation_dim, latent_dim)`
            Independent loading-matrix draws. Structurally inactive entries are
            exactly zero.
        """
        with torch.no_grad():
            return self.rsample(sample_shape, generator=generator)

    def rsample(
        self,
        sample_shape: torch.Size | tuple[int, ...] | list[int] = (),
        *,
        generator: torch.Generator | None = None,
    ) -> torch.Tensor:
        """Draw reparameterized loading matrices that preserve autograd.

        Parameters
        ----------
        sample_shape : torch.Size or sequence of int, optional
            Leading dimensions of independent draws.
        generator : torch.Generator, optional
            Random-number generator used to draw the samples. Its device must
            match the posterior parameter device.

        Returns
        -------
        Tensor of float, shape `(*sample_shape, observation_dim, latent_dim)`
            Independent loading-matrix draws. Structurally inactive entries are
            exactly zero.
        """
        # Each observation row has its own Gaussian vector. Requested draws add
        # leading dimensions without expanding the stored covariance factors.
        # noise: (*sample_shape, observation_dim, latent_dim)
        noise_shape = torch.Size(sample_shape) + self.mean.shape
        noise = torch.randn(
            noise_shape,
            dtype=self.mean.dtype,
            device=self.mean.device,
            generator=generator,
        )

        # Treat each noise vector as a column so the row-wise covariance factors
        # can transform it through batched matrix multiplication. The factors
        # broadcast across the requested sample dimensions.
        # covariance_factor: (observation_dim, latent_dim, latent_dim)
        # noise.unsqueeze(-1):
        #     (*sample_shape, observation_dim, latent_dim, 1)
        # deviation before squeeze:
        #     (*sample_shape, observation_dim, latent_dim, 1)
        deviation = torch.matmul(self.covariance_factor, noise.unsqueeze(-1)).squeeze(
            -1
        )
        # deviation: (*sample_shape, observation_dim, latent_dim)
        # Masked factor rows make inactive deviations exact zeros.
        return self.mean + deviation

    @property
    def expected_square(self) -> torch.Tensor:
        """Elementwise expected square of each loading coefficient.

        The returned tensor has shape `(observation_dim, latent_dim)`.
        """
        # For a covariance factor L, diag(L L^T) is the squared norm of each row.
        # Computing the norms directly avoids a temporary with shape
        # (observation_dim, latent_dim, latent_dim).
        covariance_diagonal = torch.linalg.vector_norm(
            self.covariance_factor, dim=-1
        ).square()
        return self.mean.square() + covariance_diagonal

    @property
    def posterior_mean_column_squared_norm(self) -> torch.Tensor:
        """Squared norm of each groupwise loading posterior-mean column.

        The returned tensor has shape `(n_groups, latent_dim)`.
        """
        squared_mean = self.mean.square()
        return torch.stack(
            tuple(
                squared_mean[group_slice].sum(dim=0)
                for group_slice in self.group_layout.slices
            )
        )

    @property
    def expected_column_squared_norm(self) -> torch.Tensor:
        """Expected squared norm of each groupwise loading column.

        The expectation includes posterior-mean and covariance contributions. The
        returned tensor has shape `(n_groups, latent_dim)`.
        """
        expected_square = self.expected_square
        return torch.stack(
            tuple(
                expected_square[group_slice].sum(dim=0)
                for group_slice in self.group_layout.slices
            )
        )


@dataclass(frozen=True, slots=True, eq=False)
class BayesianGaussianObservationPosterior:
    """Represent the parameter posterior for a Gaussian observation model.

    Parameters
    ----------
    loading : GaussianLoadingPosterior
        Posterior over the grouped loading matrix.
    ard : GammaPosterior
        Posterior over automatic relevance determination (ARD) parameters, with
        shape `(n_groups, latent_dim)`.
    offset : DiagonalGaussianPosterior
        Posterior over observation offsets, with shape `(observation_dim,)`.
    noise_precision : GammaPosterior
        Posterior over observation-noise precisions, with shape
        `(observation_dim,)`.

    Raises
    ------
    TypeError
        If a component has an incompatible type.
    ValueError
        If component shapes, dtypes, or devices are incompatible.

    Notes
    -----
    ARD shape and rate entries for structurally inactive loading blocks are
    replaced with one. These finite placeholders have zero gradients and must be
    excluded from evidence and analysis calculations using `loading.loading_mask`.
    """

    loading: GaussianLoadingPosterior
    ard: GammaPosterior
    offset: DiagonalGaussianPosterior
    noise_precision: GammaPosterior

    def __post_init__(self) -> None:
        component_types = (
            ("loading", self.loading, GaussianLoadingPosterior),
            ("ard", self.ard, GammaPosterior),
            ("offset", self.offset, DiagonalGaussianPosterior),
            ("noise_precision", self.noise_precision, GammaPosterior),
        )
        for name, component, expected_type in component_types:
            if not isinstance(component, expected_type):
                msg = f"{name} must be a {expected_type.__name__} object."
                raise TypeError(msg)

        if self.ard.shape.shape != self.loading.loading_mask.shape:
            msg = "ard must have shape (n_groups, latent_dim)."
            raise ValueError(msg)

        observation_shape = (self.observation_dim,)
        if self.offset.mean.shape != observation_shape:
            msg = "offset must have shape (observation_dim,)."
            raise ValueError(msg)
        if self.noise_precision.shape.shape != observation_shape:
            msg = "noise_precision must have shape (observation_dim,)."
            raise ValueError(msg)

        component_parameters = (
            ("ard", self.ard.shape),
            ("offset", self.offset.mean),
            ("noise_precision", self.noise_precision.shape),
        )
        for name, parameter in component_parameters:
            if parameter.dtype != self.loading.mean.dtype:
                msg = f"{name} and loading must have identical dtypes."
                raise ValueError(msg)
            if parameter.device != self.loading.mean.device:
                msg = f"{name} and loading must be on the same device."
                raise ValueError(msg)

        # The loading mask is the structural authority for the joint posterior.
        # Constant branches prevent inactive ARD values and gradients from leaking
        # into later computations that retain the full explicit tensor shape.
        active_mask = self.loading.loading_mask
        object.__setattr__(
            self,
            "ard",
            GammaPosterior(
                shape=torch.where(
                    active_mask,
                    self.ard.shape,
                    torch.ones_like(self.ard.shape),
                ),
                rate=torch.where(
                    active_mask,
                    self.ard.rate,
                    torch.ones_like(self.ard.rate),
                ),
            ),
        )

    @property
    def group_layout(self) -> GroupLayout:
        """Contiguous observation-group layout."""
        return self.loading.group_layout

    @property
    def observation_dim(self) -> int:
        """Dimensionality of the observation space."""
        return self.loading.observation_dim

    @property
    def latent_dim(self) -> int:
        """Dimensionality of the latent space."""
        return self.loading.latent_dim

    @property
    def mean_parameters(self) -> GaussianObservationParams:
        """Concrete observation parameters formed from posterior means."""
        return GaussianObservationParams(
            loading=self.loading.mean,
            offset=self.offset.mean,
            noise_precision=self.noise_precision.mean,
        )

    def sample(
        self,
        sample_shape: torch.Size | tuple[int, ...] | list[int] = (),
        *,
        generator: torch.Generator | None = None,
    ) -> BayesianGaussianObservationSample:
        """Draw complete observation parameters without tracking gradients.

        Parameters
        ----------
        sample_shape : torch.Size or sequence of int, optional
            Leading dimensions of independent parameter draws.
        generator : torch.Generator, optional
            Random-number generator used for every component draw. Its device
            must match the posterior parameter device.

        Returns
        -------
        BayesianGaussianObservationSample
            Sampled likelihood parameters and ARD values.
        """
        with torch.no_grad():
            return self.rsample(sample_shape, generator=generator)

    def rsample(
        self,
        sample_shape: torch.Size | tuple[int, ...] | list[int] = (),
        *,
        generator: torch.Generator | None = None,
    ) -> BayesianGaussianObservationSample:
        """Draw complete reparameterized observation parameters.

        Parameters
        ----------
        sample_shape : torch.Size or sequence of int, optional
            Leading dimensions of independent parameter draws.
        generator : torch.Generator, optional
            Random-number generator used for every component draw. Its device
            must match the posterior parameter device.

        Returns
        -------
        BayesianGaussianObservationSample
            Sampled likelihood parameters and ARD values that preserve autograd
            connectivity to active posterior parameters.

        Notes
        -----
        The variational posterior factorizes across loadings, ARD parameters,
        offsets, and noise precisions. Component draws are therefore independent
        conditional on the supplied random-number generator state.
        """
        sample_shape = torch.Size(sample_shape)
        params = GaussianObservationParams(
            loading=self.loading.rsample(sample_shape, generator=generator),
            offset=self.offset.rsample(sample_shape, generator=generator),
            noise_precision=self.noise_precision.rsample(
                sample_shape,
                generator=generator,
            ),
        )
        return BayesianGaussianObservationSample(
            group_layout=self.group_layout,
            params=params,
            ard=self.ard.rsample(sample_shape, generator=generator),
            loading_mask=self.loading.loading_mask,
        )
