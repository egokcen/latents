"""Variational initialization for group factor analysis."""

import math

import torch

from latents.distributions import DiagonalGaussianPosterior, GammaPosterior
from latents.gfa.fitting.variational import GFAVariationalState
from latents.gfa.functional import update_ard_posterior
from latents.observation.gaussian import (
    BayesianGaussianObservationPosterior,
    BayesianGaussianObservationPrior,
    GaussianLoadingPosterior,
)
from latents.state import StaticLatentPosterior


def initialize_gfa_variational_state(
    observations: torch.Tensor,
    observation_prior: BayesianGaussianObservationPrior,
    *,
    generator: torch.Generator | None = None,
    latent_covariance_fraction: float = 0.5,
    loading_covariance_fraction: float = 0.5,
) -> GFAVariationalState:
    """Initialize a proper, moment-balanced GFA variational distribution.

    Parameters
    ----------
    observations : Tensor of float, shape (n_samples, observation_dim)
        Finite, feature-last static observations. At least two samples are
        required to estimate marginal sample variances.
    observation_prior : BayesianGaussianObservationPrior
        Prior defining the group layout, latent dimensionality, and structural
        loading mask.
    generator : torch.Generator or None, default None
        Generator controlling the randomized latent and loading means. Its
        device must match `observations`. `None` uses PyTorch's default
        generator for the observation device.
    latent_covariance_fraction : float, default 0.5
        Fraction of the unit initial latent second moment assigned to posterior
        covariance. Must lie strictly between zero and one.
    loading_covariance_fraction : float, default 0.5
        Fraction of each loading's data-scaled initial second moment assigned to
        posterior covariance. Must lie strictly between zero and one.

    Returns
    -------
    GFAVariationalState
        Complete initial variational state with proper active Gaussian
        covariances and finite Gamma parameters.

    Raises
    ------
    TypeError
        If an input has an incompatible type.
    ValueError
        If shapes, dtypes, devices, fraction values, or observation values are
        incompatible.

    Notes
    -----
    If ``rho_x`` is `latent_covariance_fraction`, latent means are drawn with
    covariance ``(1 - rho_x) I`` and every latent posterior uses covariance
    ``rho_x I``. The expected initial latent second moment is therefore the
    identity matrix.

    Loading means and covariances divide a group-level marginal variance scale
    in the same way. The scale is divided among the active latent variables so
    each observation row has that group-level expected loading energy.

    The offset mean is initialized to the sample mean. Its variance uses the
    Gaussian conditional precision from the prior and initialized noise
    precision, rather than inheriting the potentially very broad prior variance.

    Marginal sample variances are bounded below by machine epsilon. The bound is
    only a guard for constant observed dimensions; it does not determine the
    posterior covariance fractions.
    """
    if not isinstance(observations, torch.Tensor):
        msg = "observations must be a torch.Tensor."
        raise TypeError(msg)
    if not torch.is_floating_point(observations):
        msg = "observations must be a floating-point tensor."
        raise TypeError(msg)
    if not isinstance(observation_prior, BayesianGaussianObservationPrior):
        msg = "observation_prior must be a BayesianGaussianObservationPrior object."
        raise TypeError(msg)
    if generator is not None and not isinstance(generator, torch.Generator):
        msg = "generator must be a torch.Generator object or None."
        raise TypeError(msg)

    fractions = (
        ("latent_covariance_fraction", latent_covariance_fraction),
        ("loading_covariance_fraction", loading_covariance_fraction),
    )
    for name, fraction in fractions:
        if type(fraction) is not float:
            msg = f"{name} must be a float."
            raise TypeError(msg)
        if not math.isfinite(fraction) or not 0 < fraction < 1:
            msg = f"{name} must lie strictly between zero and one."
            raise ValueError(msg)

    if observations.ndim != 2:
        msg = "observations must have shape (n_samples, observation_dim)."
        raise ValueError(msg)
    if observations.shape[0] < 2:
        msg = "observations must contain at least two samples."
        raise ValueError(msg)
    if observations.shape[1] != observation_prior.observation_dim:
        msg = "observations and observation_prior must have the same observation_dim."
        raise ValueError(msg)
    if observations.dtype != observation_prior.ard_shape.dtype:
        msg = "observations and observation_prior must have identical dtypes."
        raise ValueError(msg)
    if observations.device != observation_prior.ard_shape.device:
        msg = "observations and observation_prior must be on the same device."
        raise ValueError(msg)
    if generator is not None and generator.device != observations.device:
        msg = "generator and observations must be on the same device."
        raise ValueError(msg)
    # Initialization is an infrequent solver boundary. Rejecting non-finite data
    # here is worth one device synchronization because every returned posterior
    # parameter must be mathematically valid.
    if not torch.isfinite(observations).all():
        msg = "observations must contain only finite values."
        raise ValueError(msg)

    n_samples, observation_dim = observations.shape
    latent_dim = observation_prior.latent_dim
    dtype = observations.dtype
    device = observations.device

    offset_mean = observations.mean(dim=0)
    centered_observations = observations - offset_mean
    feature_variance = centered_observations.square().sum(dim=0) / (n_samples - 1)
    minimum_variance = observations.new_tensor(torch.finfo(dtype).eps)
    feature_variance = feature_variance.clamp_min(minimum_variance)

    latent_mean_scale = math.sqrt(1 - latent_covariance_fraction)
    latent_mean = latent_mean_scale * torch.randn(
        n_samples,
        latent_dim,
        dtype=dtype,
        device=device,
        generator=generator,
    )
    latent_covariance_cholesky = math.sqrt(latent_covariance_fraction) * torch.eye(
        latent_dim,
        dtype=dtype,
        device=device,
    )
    latent_posterior = StaticLatentPosterior(
        mean=latent_mean,
        covariance_cholesky=latent_covariance_cholesky,
    )

    # Average marginal variance provides one robust loading-energy scale per
    # group without requiring a full covariance eigendecomposition.
    # feature_variance: (observation_dim,) -> group_variance: (n_groups,)
    group_variance = torch.stack(
        tuple(
            feature_variance[group_slice].mean()
            for group_slice in observation_prior.group_layout.slices
        )
    )
    active_latent_count = observation_prior.loading_mask.sum(dim=-1).clamp_min(1)
    # Divide the group energy among active latent variables, then repeat that
    # scale for every observation row belonging to the group.
    # (n_groups,) -> (observation_dim, 1)
    group_loading_second_moment = group_variance / active_latent_count.to(dtype)
    observation_loading_second_moment = torch.cat(
        tuple(
            group_loading_second_moment[group_index].expand(group_dim, 1)
            for group_index, group_dim in enumerate(observation_prior.group_layout.dims)
        ),
        dim=0,
    )

    loading_mean_scale = torch.sqrt(
        (1 - loading_covariance_fraction) * observation_loading_second_moment
    )
    loading_mean = loading_mean_scale * torch.randn(
        observation_dim,
        latent_dim,
        dtype=dtype,
        device=device,
        generator=generator,
    )
    # The initial row-wise loading covariances are diagonal but retain the full
    # factor representation required by later CAVI updates.
    # (observation_dim, 1) -> (observation_dim, latent_dim, latent_dim)
    loading_std = torch.sqrt(
        loading_covariance_fraction * observation_loading_second_moment
    ).expand(-1, latent_dim)
    loading_posterior = GaussianLoadingPosterior(
        group_layout=observation_prior.group_layout,
        mean=loading_mean,
        covariance_factor=torch.diag_embed(loading_std),
        loading_mask=observation_prior.loading_mask,
    )

    ard_posterior = update_ard_posterior(loading_posterior, observation_prior)
    noise_precision_shape = observation_prior.noise_precision_shape + 0.5 * n_samples
    noise_precision_posterior = GammaPosterior(
        shape=noise_precision_shape,
        # Moment matching E[phi] = 1 / sample_variance gives rate = shape / E[phi].
        rate=noise_precision_shape * feature_variance,
    )
    # Independent Gaussian observations add precision about their shared offset.
    # The initialized conditional precision is beta + n_samples * E[phi].
    offset_precision = (
        observation_prior.offset_precision + n_samples * noise_precision_posterior.mean
    )
    offset_posterior = DiagonalGaussianPosterior(
        mean=offset_mean,
        std=offset_precision.rsqrt(),
    )
    observation_posterior = BayesianGaussianObservationPosterior(
        loading=loading_posterior,
        ard=ard_posterior,
        offset=offset_posterior,
        noise_precision=noise_precision_posterior,
    )

    return GFAVariationalState(
        observation_posterior=observation_posterior,
        latent_posterior=latent_posterior,
    )
