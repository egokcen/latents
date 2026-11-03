"""Shared tensor functions for group factor analysis variational updates."""

import torch
import torch.nn.functional as functional

from latents.gfa.fitting._variational_parameters import GFAVariationalParameters


def infer_latent_parameters(
    observations: torch.Tensor,
    loading_mean: torch.Tensor,
    loading_covariance_factor: torch.Tensor,
    offset_mean: torch.Tensor,
    expected_noise_precision: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Infer static latent posterior parameters from observation tensors.

    Parameters
    ----------
    observations : Tensor of float, shape (n_samples, observation_dim)
        Feature-last static observations.
    loading_mean : Tensor of float, shape (observation_dim, latent_dim)
        Loading posterior mean for the supplied observation dimensions.
    loading_covariance_factor : Tensor of float
        Row-wise loading covariance factors for the supplied observation
        dimensions, with shape `(observation_dim, latent_dim, latent_dim)`.
    offset_mean : Tensor of float, shape (observation_dim,)
        Observation-offset posterior means for the supplied dimensions.
    expected_noise_precision : Tensor of float, shape (observation_dim,)
        Expected observation-noise precisions for the supplied dimensions.

    Returns
    -------
    mean : Tensor of float, shape (n_samples, latent_dim)
        Inferred latent posterior means.
    covariance_cholesky : Tensor of float, shape (latent_dim, latent_dim)
        Shared Cholesky factor of the latent posterior covariance.

    Notes
    -----
    The calculation assumes an independent standard-normal prior over each
    latent vector. This internal function assumes that a public function or
    solver has already established compatible shapes, dtypes, and devices. It
    does not mutate, clone, or detach its inputs.
    """
    # E[c_d c_d^T] combines each loading row's mean outer product and
    # covariance: (observation_dim, latent_dim, latent_dim).
    loading_second_moment = (
        loading_mean.unsqueeze(-1) * loading_mean.unsqueeze(-2)
        + loading_covariance_factor @ loading_covariance_factor.mT
    )

    # Weight each loading-row second moment by its expected noise precision,
    # then sum over observation dimensions.
    # (observation_dim,) x (observation_dim, latent_dim, latent_dim)
    # -> (latent_dim, latent_dim)
    expected_data_precision = (
        expected_noise_precision[:, None, None] * loading_second_moment
    ).sum(dim=0)
    posterior_precision = (
        torch.eye(
            loading_mean.shape[1],
            dtype=observations.dtype,
            device=observations.device,
        )
        + expected_data_precision
    )
    precision_cholesky = torch.linalg.cholesky(posterior_precision)

    # Distribute centering and precision weighting across the product. This
    # avoids centered and precision-weighted observation tensors of shape
    # (n_samples, observation_dim).
    # weighted_loading: (observation_dim, latent_dim)
    weighted_loading = expected_noise_precision[:, None] * loading_mean
    # observations @ weighted_loading: (n_samples, latent_dim)
    # offset_mean @ weighted_loading: (latent_dim,)
    natural_parameter = observations @ weighted_loading - offset_mean @ weighted_loading
    mean = torch.cholesky_solve(natural_parameter.mT, precision_cholesky).mT

    # Return the covariance representation used by StaticLatentPosterior
    # without introducing a generic matrix inverse.
    covariance = torch.cholesky_inverse(precision_cholesky)
    covariance = 0.5 * (covariance + covariance.mT)
    covariance_cholesky = torch.linalg.cholesky(covariance)
    # Cholesky factors may use column-major-style strides. Normalize the
    # returned layout so initialization and later compiled iterations agree.
    covariance_cholesky = covariance_cholesky.contiguous()
    return mean, covariance_cholesky


def expected_reconstruction_error(
    observations: torch.Tensor,
    loading_mean: torch.Tensor,
    loading_covariance_factor: torch.Tensor,
    offset_mean: torch.Tensor,
    offset_std: torch.Tensor,
    latent_mean: torch.Tensor,
    latent_covariance_cholesky: torch.Tensor,
) -> torch.Tensor:
    """Compute expected squared reconstruction error by observed dimension.

    Parameters
    ----------
    observations : Tensor of float, shape (n_samples, observation_dim)
        Feature-last static observations.
    loading_mean : Tensor of float, shape (observation_dim, latent_dim)
        Current loading posterior mean.
    loading_covariance_factor : Tensor of float
        Current row-wise loading covariance factors, with shape
        `(observation_dim, latent_dim, latent_dim)`.
    offset_mean : Tensor of float, shape (observation_dim,)
        Current observation-offset posterior mean.
    offset_std : Tensor of float, shape (observation_dim,)
        Current observation-offset posterior standard deviation.
    latent_mean : Tensor of float, shape (n_samples, latent_dim)
        Current latent posterior mean.
    latent_covariance_cholesky : Tensor of float, shape (latent_dim, latent_dim)
        Shared Cholesky factor of the latent posterior covariance.

    Returns
    -------
    Tensor of float, shape (observation_dim,)
        Expected squared reconstruction error summed over samples.

    Notes
    -----
    This internal function assumes that a public function or solver has already
    established compatible shapes, dtypes, and devices. It does not mutate,
    clone, or detach its inputs.
    """
    # A single linear operation forms the posterior-mean prediction with its
    # offset. This avoids separate matrix-product and centered-observation
    # tensors of shape (n_samples, observation_dim).
    # latent_mean: (n_samples, latent_dim), loading_mean:
    # (observation_dim, latent_dim) -> mean_prediction:
    # (n_samples, observation_dim)
    mean_prediction = functional.linear(latent_mean, loading_mean, offset_mean)
    mean_residual = observations - mean_prediction

    # Decompose Var(c_d^T x_n) into positive covariance contributions. This
    # avoids subtracting the squared mean projection from its second moment.
    latent_covariance = latent_covariance_cholesky @ latent_covariance_cholesky.mT
    latent_mean_outer_sum = latent_mean.mT @ latent_mean
    n_samples = observations.shape[0]

    # loading_mean: (observation_dim, latent_dim), latent_covariance:
    # (latent_dim, latent_dim) -> (observation_dim,)
    loading_mean_variance = n_samples * (
        (loading_mean @ latent_covariance) * loading_mean
    ).sum(dim=-1)

    # The covariance contribution is tr(L L^T A) = sum(L * (A L)), where L is
    # each loading covariance factor and A is the summed latent second moment.
    # This form avoids constructing loading covariance and second-moment tensors.
    # A: (latent_dim, latent_dim), L: (observation_dim, latent_dim, latent_dim)
    # -> (observation_dim,)
    summed_latent_second_moment = n_samples * latent_covariance + latent_mean_outer_sum
    covariance_weighted_factor = summed_latent_second_moment @ loading_covariance_factor
    loading_covariance_variance = (
        loading_covariance_factor * covariance_weighted_factor
    ).sum(dim=(-2, -1))

    return (
        torch.linalg.vector_norm(mean_residual, dim=0).square()
        + n_samples * offset_std.square()
        + loading_mean_variance
        + loading_covariance_variance
    )


def update_noise_precision_parameters(
    observations: torch.Tensor,
    loading_mean: torch.Tensor,
    loading_covariance_factor: torch.Tensor,
    offset_mean: torch.Tensor,
    offset_std: torch.Tensor,
    latent_mean: torch.Tensor,
    latent_covariance_cholesky: torch.Tensor,
    prior_shape: torch.Tensor,
    prior_rate: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute the observation-noise precision variational parameters.

    Parameters
    ----------
    observations : Tensor of float, shape (n_samples, observation_dim)
        Feature-last static observations.
    loading_mean : Tensor of float, shape (observation_dim, latent_dim)
        Current loading posterior mean.
    loading_covariance_factor : Tensor of float
        Current row-wise loading covariance factors, with shape
        `(observation_dim, latent_dim, latent_dim)`.
    offset_mean : Tensor of float, shape (observation_dim,)
        Current observation-offset posterior mean.
    offset_std : Tensor of float, shape (observation_dim,)
        Current observation-offset posterior standard deviation.
    latent_mean : Tensor of float, shape (n_samples, latent_dim)
        Current latent posterior mean.
    latent_covariance_cholesky : Tensor of float, shape (latent_dim, latent_dim)
        Shared Cholesky factor of the latent posterior covariance.
    prior_shape : Tensor of float, shape (observation_dim,)
        Prior Gamma shape parameters.
    prior_rate : Tensor of float, shape (observation_dim,)
        Prior Gamma rate parameters.

    Returns
    -------
    shape : Tensor of float, shape (observation_dim,)
        Updated noise-precision posterior shape parameters.
    rate : Tensor of float, shape (observation_dim,)
        Updated noise-precision posterior rate parameters.

    Notes
    -----
    This internal function assumes that a public function or solver has already
    established compatible shapes, dtypes, and devices. It does not mutate,
    clone, or detach its inputs.
    """
    shape = prior_shape + 0.5 * observations.shape[0]
    reconstruction_error = expected_reconstruction_error(
        observations,
        loading_mean,
        loading_covariance_factor,
        offset_mean,
        offset_std,
        latent_mean,
        latent_covariance_cholesky,
    )
    rate = prior_rate + 0.5 * reconstruction_error
    return shape, rate


def apply_private_variance_bound(
    shape: torch.Tensor,
    rate: torch.Tensor,
    minimum_private_variance: torch.Tensor,
) -> torch.Tensor:
    """Apply lower bounds to reciprocal mean noise precisions.

    Parameters
    ----------
    shape : Tensor of float, shape (observation_dim,)
        Noise-precision posterior shape parameters.
    rate : Tensor of float, shape (observation_dim,)
        Noise-precision posterior rate parameters.
    minimum_private_variance : Tensor of float, shape (observation_dim,)
        Lower bound for the reciprocal posterior mean precision of each
        observed dimension.

    Returns
    -------
    Tensor of float, shape (observation_dim,)
        Rates adjusted only where the private-variance bound is active.

    Notes
    -----
    The bounded quantity is `1 / E[precision]`, which equals `rate / shape`
    under the shape-rate parameterization. It is not the posterior expectation
    of the inverse precision.

    This internal function assumes that a public function or solver has already
    validated compatible shapes, dtypes, and devices. It does not mutate,
    clone, or detach its inputs.
    """
    private_variance = rate / shape
    return torch.where(
        private_variance < minimum_private_variance,
        shape * minimum_private_variance,
        rate,
    )


def update_ard_parameters(
    loading_mean: torch.Tensor,
    loading_covariance_factor: torch.Tensor,
    prior_shape: torch.Tensor,
    prior_rate: torch.Tensor,
    group_dims: tuple[int, ...],
    loading_mask: torch.Tensor | None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute the automatic relevance determination variational parameters.

    Parameters
    ----------
    loading_mean : Tensor of float, shape (observation_dim, latent_dim)
        Current loading posterior mean.
    loading_covariance_factor : Tensor of float
        Current row-wise loading covariance factors, with shape
        `(observation_dim, latent_dim, latent_dim)`.
    prior_shape : Tensor of float, shape (n_groups, latent_dim)
        Prior automatic relevance determination (ARD) shape parameters.
    prior_rate : Tensor of float, shape (n_groups, latent_dim)
        Prior ARD rate parameters.
    group_dims : tuple of int
        Number of contiguous observation dimensions in each group.
    loading_mask : Tensor of bool, shape (n_groups, latent_dim), or None
        Exact structural activity mask for loading blocks. `None` indicates
        that every loading block is active and skips placeholder masking.

    Returns
    -------
    shape : Tensor of float, shape (n_groups, latent_dim)
        Updated ARD posterior shape parameters.
    rate : Tensor of float, shape (n_groups, latent_dim)
        Updated ARD posterior rate parameters.

    Notes
    -----
    This internal function assumes that a public function or solver has
    already established compatible shapes, dtypes, devices, and group
    dimensions. It does not mutate, clone, or detach its inputs.

    Structurally inactive entries are returned as finite unit-shape,
    unit-rate placeholders with zero gradients.
    """
    # For each loading coefficient, E[c_dj^2] is the squared mean plus the
    # matching diagonal entry of its row-wise covariance.
    # loading_mean: (observation_dim, latent_dim)
    # loading_covariance_factor:
    #     (observation_dim, latent_dim, latent_dim)
    # -> loading_expected_square: (observation_dim, latent_dim)
    loading_expected_square = (
        loading_mean.square()
        + torch.linalg.vector_norm(
            loading_covariance_factor,
            dim=-1,
        ).square()
    )

    # Sum loading energy over the contiguous observation rows in each group.
    # (observation_dim, latent_dim) -> (n_groups, latent_dim)
    group_loading_energy = torch.stack(
        tuple(
            group_values.sum(dim=0)
            for group_values in torch.split(
                loading_expected_square,
                group_dims,
                dim=0,
            )
        )
    )

    # Every active ARD variable governs one coefficient per observation row in
    # its group, contributing one half to the conjugate Gamma shape.
    shape = torch.stack(
        tuple(
            prior_shape[group_index] + 0.5 * group_dim
            for group_index, group_dim in enumerate(group_dims)
        )
    )
    rate = prior_rate + 0.5 * group_loading_energy

    if loading_mask is not None:
        shape = torch.where(loading_mask, shape, torch.ones_like(shape))
        rate = torch.where(loading_mask, rate, torch.ones_like(rate))
    return shape, rate


def update_loading_parameters(
    observations: torch.Tensor,
    latent_mean: torch.Tensor,
    latent_covariance_cholesky: torch.Tensor,
    expected_ard: torch.Tensor,
    offset_mean: torch.Tensor,
    expected_noise_precision: torch.Tensor,
    group_dims: tuple[int, ...],
    loading_mask: torch.Tensor | None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute the grouped loading-matrix variational parameters.

    Parameters
    ----------
    observations : Tensor of float, shape (n_samples, observation_dim)
        Feature-last static observations.
    latent_mean : Tensor of float, shape (n_samples, latent_dim)
        Current latent posterior mean.
    latent_covariance_cholesky : Tensor of float, shape (latent_dim, latent_dim)
        Shared Cholesky factor of the latent posterior covariance.
    expected_ard : Tensor of float, shape (n_groups, latent_dim)
        Current expected automatic relevance determination (ARD) precisions.
    offset_mean : Tensor of float, shape (observation_dim,)
        Current observation-offset posterior mean.
    expected_noise_precision : Tensor of float, shape (observation_dim,)
        Current expected observation-noise precisions.
    group_dims : tuple of int
        Number of contiguous observation dimensions in each group.
    loading_mask : Tensor of bool, shape (n_groups, latent_dim), or None
        Exact structural activity mask for loading blocks. `None` indicates
        that every loading block is active and skips masking operations.

    Returns
    -------
    mean : Tensor of float, shape (observation_dim, latent_dim)
        Updated loading posterior means.
    covariance_factor : Tensor of float, shape (observation_dim, latent_dim, latent_dim)
        Updated lower-triangular square-root factors of the row-wise loading
        covariances.

    Notes
    -----
    This internal function assumes that a public function or solver has
    already established compatible shapes, dtypes, devices, and group
    dimensions. It does not mutate, clone, or detach its inputs.

    When structural constraints are present, inactive coordinates receive an
    independent unit precision during the fixed-size solve. Exact zeros are
    restored in the returned mean and both latent dimensions of each
    covariance factor.
    """
    # Repeat each group-level ARD mean for the observation rows in that group.
    # expected_ard: (n_groups, latent_dim)
    # -> observation_ard_mean: (observation_dim, latent_dim)
    observation_ard_mean = torch.cat(
        tuple(
            expected_ard[group_index].expand(group_dim, -1)
            for group_index, group_dim in enumerate(group_dims)
        ),
        dim=0,
    )

    latent_covariance = latent_covariance_cholesky @ latent_covariance_cholesky.mT
    summed_latent_second_moment = (
        observations.shape[0] * latent_covariance + latent_mean.mT @ latent_mean
    )

    # Each observation row has its own posterior precision. The latent second
    # moment is shared across those row-wise systems.
    # (observation_dim, latent_dim) -> (observation_dim, latent_dim, latent_dim)
    posterior_precision = torch.diag_embed(observation_ard_mean) + (
        expected_noise_precision[:, None, None] * summed_latent_second_moment
    )

    observation_loading_mask = None
    factor_mask = None
    if loading_mask is not None:
        # loading_mask: (n_groups, latent_dim)
        # -> observation_loading_mask: (observation_dim, latent_dim)
        observation_loading_mask = torch.cat(
            tuple(
                loading_mask[group_index].expand(group_dim, -1)
                for group_index, group_dim in enumerate(group_dims)
            ),
            dim=0,
        )
        # Remove active-inactive couplings, then give inactive coordinates an
        # independent unit precision so every fixed-size system remains finite.
        # observation_loading_mask: (observation_dim, latent_dim)
        # -> factor_mask: (observation_dim, latent_dim, latent_dim)
        factor_mask = observation_loading_mask.unsqueeze(
            -1
        ) & observation_loading_mask.unsqueeze(-2)
        posterior_precision = torch.where(
            factor_mask,
            posterior_precision,
            torch.zeros_like(posterior_precision),
        ) + torch.diag_embed((~observation_loading_mask).to(dtype=observations.dtype))

    precision_cholesky = torch.linalg.cholesky(posterior_precision)
    # Distribute centering across the cross-product to avoid a centered
    # observation tensor of shape (n_samples, observation_dim).
    # observations.mT @ latent_mean: (observation_dim, latent_dim)
    # offset_mean[:, None] * latent_mean.sum(dim=0):
    #     (observation_dim, latent_dim)
    observation_latent_cross = observations.mT @ latent_mean - (
        offset_mean[:, None] * latent_mean.sum(dim=0)
    )
    mean = expected_noise_precision[:, None] * torch.cholesky_solve(
        observation_latent_cross.unsqueeze(-1),
        precision_cholesky,
    ).squeeze(-1)

    covariance = torch.cholesky_inverse(precision_cholesky)
    covariance = 0.5 * (covariance + covariance.mT)
    covariance_factor = torch.linalg.cholesky(covariance)

    if observation_loading_mask is not None and factor_mask is not None:
        mean = torch.where(
            observation_loading_mask,
            mean,
            torch.zeros_like(mean),
        )
        covariance_factor = torch.where(
            factor_mask,
            covariance_factor,
            torch.zeros_like(covariance_factor),
        )

    # Cholesky factors may use column-major-style strides. A consistent
    # contiguous layout avoids layout-specific compiled graphs and makes later
    # diagonal and reduction operations more efficient.
    covariance_factor = covariance_factor.contiguous()
    return mean, covariance_factor


def update_offset_parameters(
    observations: torch.Tensor,
    loading_mean: torch.Tensor,
    latent_mean: torch.Tensor,
    expected_noise_precision: torch.Tensor,
    prior_offset_precision: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute the Gaussian observation-offset variational parameters.

    Parameters
    ----------
    observations : Tensor of float, shape (n_samples, observation_dim)
        Feature-last static observations.
    loading_mean : Tensor of float, shape (observation_dim, latent_dim)
        Current loading posterior mean.
    latent_mean : Tensor of float, shape (n_samples, latent_dim)
        Current latent posterior mean.
    expected_noise_precision : Tensor of float, shape (observation_dim,)
        Current expected observation-noise precisions.
    prior_offset_precision : Tensor of float, shape (observation_dim,)
        Prior precision for each observation offset.

    Returns
    -------
    mean : Tensor of float, shape (observation_dim,)
        Updated offset posterior means.
    std : Tensor of float, shape (observation_dim,)
        Updated offset posterior standard deviations.

    Notes
    -----
    This internal function assumes that a public function or solver has already
    established compatible shapes, dtypes, and devices. It does not mutate,
    clone, or detach its inputs.
    """
    posterior_variance = (
        prior_offset_precision + observations.shape[0] * expected_noise_precision
    ).reciprocal()

    # Sum before subtracting the loading contribution to avoid prediction and
    # residual tensors of shape (n_samples, observation_dim).
    # latent_mean.sum(dim=0) @ loading_mean.mT: (observation_dim,)
    residual_sum = observations.sum(dim=0) - (latent_mean.sum(dim=0) @ loading_mean.mT)
    mean = posterior_variance * expected_noise_precision * residual_sum
    return mean, posterior_variance.sqrt()


def cavi_parameter_step(
    observations: torch.Tensor,
    parameters: GFAVariationalParameters,
    *,
    prior_ard_shape: torch.Tensor,
    prior_ard_rate: torch.Tensor,
    prior_offset_precision: torch.Tensor,
    prior_noise_precision_shape: torch.Tensor,
    prior_noise_precision_rate: torch.Tensor,
    group_dims: tuple[int, ...],
    loading_mask: torch.Tensor | None,
    minimum_private_variance: torch.Tensor | None,
) -> GFAVariationalParameters:
    """Perform one CAVI iteration over variational parameter tensors.

    Parameters
    ----------
    observations : Tensor of float, shape (n_samples, observation_dim)
        Feature-last static observations.
    parameters : GFAVariationalParameters
        Variational parameters at the start of the iteration.
    prior_ard_shape : Tensor of float, shape (n_groups, latent_dim)
        Prior automatic relevance determination (ARD) shape parameters.
    prior_ard_rate : Tensor of float, shape (n_groups, latent_dim)
        Prior ARD rate parameters.
    prior_offset_precision : Tensor of float, shape (observation_dim,)
        Prior precision for each observation offset.
    prior_noise_precision_shape : Tensor of float, shape (observation_dim,)
        Prior observation-noise precision shape parameters.
    prior_noise_precision_rate : Tensor of float, shape (observation_dim,)
        Prior observation-noise precision rate parameters.
    group_dims : tuple of int
        Number of contiguous observation dimensions in each group.
    loading_mask : Tensor of bool, shape (n_groups, latent_dim), or None
        Exact structural activity mask for loading blocks. `None` indicates
        that every loading block is active and skips masking operations.
    minimum_private_variance : Tensor of float, shape (observation_dim,), or None
        Optional lower bounds on reciprocal posterior mean noise precisions.

    Returns
    -------
    GFAVariationalParameters
        Variational parameters after one complete iteration.

    Notes
    -----
    Coordinate Ascent Variational Inference (CAVI) updates the observation
    offset, loading matrix, ARD parameters, noise precision, and latent
    variables in that order. Each coordinate receives earlier updates from the
    same iteration and later coordinates from `parameters`.

    This internal function assumes that a public function or solver has already
    established compatible shapes, dtypes, devices, group dimensions, and
    numerical policy. It does not mutate, clone, or detach its inputs.
    """
    expected_noise_precision = (
        parameters.noise_precision_shape / parameters.noise_precision_rate
    )
    offset_mean, offset_std = update_offset_parameters(
        observations,
        parameters.loading_mean,
        parameters.latent_mean,
        expected_noise_precision,
        prior_offset_precision,
    )

    expected_ard = parameters.ard_shape / parameters.ard_rate
    loading_mean, loading_covariance_factor = update_loading_parameters(
        observations,
        parameters.latent_mean,
        parameters.latent_covariance_cholesky,
        expected_ard,
        offset_mean,
        expected_noise_precision,
        group_dims,
        loading_mask,
    )
    ard_shape, ard_rate = update_ard_parameters(
        loading_mean,
        loading_covariance_factor,
        prior_ard_shape,
        prior_ard_rate,
        group_dims,
        loading_mask,
    )
    noise_precision_shape, noise_precision_rate = update_noise_precision_parameters(
        observations,
        loading_mean,
        loading_covariance_factor,
        offset_mean,
        offset_std,
        parameters.latent_mean,
        parameters.latent_covariance_cholesky,
        prior_noise_precision_shape,
        prior_noise_precision_rate,
    )
    if minimum_private_variance is not None:
        noise_precision_rate = apply_private_variance_bound(
            noise_precision_shape,
            noise_precision_rate,
            minimum_private_variance,
        )

    latent_mean, latent_covariance_cholesky = infer_latent_parameters(
        observations,
        loading_mean,
        loading_covariance_factor,
        offset_mean,
        noise_precision_shape / noise_precision_rate,
    )
    return GFAVariationalParameters(
        loading_mean=loading_mean,
        loading_covariance_factor=loading_covariance_factor,
        ard_shape=ard_shape,
        ard_rate=ard_rate,
        offset_mean=offset_mean,
        offset_std=offset_std,
        noise_precision_shape=noise_precision_shape,
        noise_precision_rate=noise_precision_rate,
        latent_mean=latent_mean,
        latent_covariance_cholesky=latent_covariance_cholesky,
    )
