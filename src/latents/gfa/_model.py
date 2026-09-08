"""Model storage for Group Factor Analysis."""

import torch
from torch import nn

from latents.data import GroupLayout
from latents.distributions import DiagonalGaussianPosterior, GammaPosterior
from latents.observation.gaussian import (
    BayesianGaussianObservationPosterior,
    BayesianGaussianObservationPrior,
    GaussianLoadingPosterior,
)


def _buffer_copy(tensor: torch.Tensor) -> torch.Tensor:
    """Return a detached copy for a model-owned buffer."""
    return tensor.detach().clone()


class _ObservationPriorBuffers(nn.Module):
    """Register a Bayesian Gaussian observation prior as module buffers."""

    def __init__(self, prior: BayesianGaussianObservationPrior) -> None:
        super().__init__()
        self.layout = prior.layout
        self.register_buffer("ard_shape", _buffer_copy(prior.ard_shape))
        self.register_buffer("ard_rate", _buffer_copy(prior.ard_rate))
        self.register_buffer("offset_precision", _buffer_copy(prior.offset_precision))
        self.register_buffer(
            "noise_precision_shape", _buffer_copy(prior.noise_precision_shape)
        )
        self.register_buffer(
            "noise_precision_rate", _buffer_copy(prior.noise_precision_rate)
        )
        self.register_buffer("loading_mask", _buffer_copy(prior.loading_mask))

    def value(self) -> BayesianGaussianObservationPrior:
        """Return the typed prior represented by the registered buffers."""
        return BayesianGaussianObservationPrior(
            layout=self.layout,
            ard_shape=self.ard_shape,
            ard_rate=self.ard_rate,
            offset_precision=self.offset_precision,
            noise_precision_shape=self.noise_precision_shape,
            noise_precision_rate=self.noise_precision_rate,
            loading_mask=self.loading_mask,
        )


class _ObservationPosteriorBuffers(nn.Module):
    """Register a Bayesian Gaussian observation posterior as module buffers."""

    def __init__(self, posterior: BayesianGaussianObservationPosterior) -> None:
        super().__init__()
        self.layout = posterior.layout
        self.register_buffer("loading_mean", _buffer_copy(posterior.loading.mean))
        self.register_buffer(
            "loading_covariance_factor",
            _buffer_copy(posterior.loading.covariance_factor),
        )
        self.register_buffer(
            "loading_mask", _buffer_copy(posterior.loading.loading_mask)
        )
        self.register_buffer("ard_shape", _buffer_copy(posterior.ard.shape))
        self.register_buffer("ard_rate", _buffer_copy(posterior.ard.rate))
        self.register_buffer("offset_mean", _buffer_copy(posterior.offset.mean))
        self.register_buffer("offset_std", _buffer_copy(posterior.offset.std))
        self.register_buffer(
            "noise_precision_shape", _buffer_copy(posterior.noise_precision.shape)
        )
        self.register_buffer(
            "noise_precision_rate", _buffer_copy(posterior.noise_precision.rate)
        )

    def value(self) -> BayesianGaussianObservationPosterior:
        """Return the typed posterior represented by the registered buffers."""
        return BayesianGaussianObservationPosterior(
            loading=GaussianLoadingPosterior(
                layout=self.layout,
                mean=self.loading_mean,
                covariance_factor=self.loading_covariance_factor,
                loading_mask=self.loading_mask,
            ),
            ard=GammaPosterior(shape=self.ard_shape, rate=self.ard_rate),
            offset=DiagonalGaussianPosterior(
                mean=self.offset_mean,
                std=self.offset_std,
            ),
            noise_precision=GammaPosterior(
                shape=self.noise_precision_shape,
                rate=self.noise_precision_rate,
            ),
        )


class GFAModel(nn.Module):
    """Store a Group Factor Analysis (GFA) model.

    Parameters
    ----------
    prior : BayesianGaussianObservationPrior
        Fixed observation-model prior. The model takes an independent copy of
        its tensors and registers them as persistent buffers.

    Attributes
    ----------
    prior : BayesianGaussianObservationPrior
        Fixed prior represented by the model's current buffers.
    observation_posterior : BayesianGaussianObservationPosterior
        Fitted posterior over observation-model parameters.
    is_fitted : bool
        Whether the model contains a fitted observation posterior.

    Raises
    ------
    TypeError
        If `prior` has an incompatible type.

    Notes
    -----
    The model stores only the fitted observation posterior. A training-data
    latent posterior belongs to the fit result rather than the persistent model.
    """

    def __init__(self, prior: BayesianGaussianObservationPrior) -> None:
        super().__init__()
        if not isinstance(prior, BayesianGaussianObservationPrior):
            msg = "prior must be a BayesianGaussianObservationPrior."
            raise TypeError(msg)
        self._prior_buffers = _ObservationPriorBuffers(prior)
        self._posterior_buffers: _ObservationPosteriorBuffers | None = None

    @property
    def prior(self) -> BayesianGaussianObservationPrior:
        """Fixed observation prior represented by the registered buffers."""
        return self._prior_buffers.value()

    @property
    def observation_posterior(self) -> BayesianGaussianObservationPosterior:
        """Fitted observation posterior represented by the registered buffers."""
        if self._posterior_buffers is None:
            msg = "GFAModel must be fitted before accessing observation_posterior."
            raise RuntimeError(msg)
        return self._posterior_buffers.value()

    @property
    def is_fitted(self) -> bool:
        """Whether the model contains a fitted observation posterior."""
        return self._posterior_buffers is not None

    @property
    def layout(self) -> GroupLayout:
        """Contiguous observation-group layout."""
        return self._prior_buffers.layout

    @property
    def observation_dim(self) -> int:
        """Dimensionality of the observation space."""
        return self.layout.dim

    @property
    def latent_dim(self) -> int:
        """Dimensionality of the latent space."""
        return self._prior_buffers.ard_shape.shape[1]

    @property
    def dtype(self) -> torch.dtype:
        """Floating-point dtype of the model state."""
        return self._prior_buffers.ard_shape.dtype

    @property
    def device(self) -> torch.device:
        """Device containing the model state."""
        return self._prior_buffers.ard_shape.device

    def _set_observation_posterior(
        self,
        posterior: BayesianGaussianObservationPosterior,
    ) -> None:
        """Store a compatible observation posterior in the model buffers."""
        if not isinstance(posterior, BayesianGaussianObservationPosterior):
            msg = "posterior must be a BayesianGaussianObservationPosterior."
            raise TypeError(msg)
        if posterior.layout != self.layout:
            msg = "posterior and model must have identical group layouts."
            raise ValueError(msg)
        if posterior.latent_dim != self.latent_dim:
            msg = "posterior and model must have identical latent dimensions."
            raise ValueError(msg)
        if posterior.loading.mean.dtype != self.dtype:
            msg = "posterior and model must have identical dtypes."
            raise ValueError(msg)
        if posterior.loading.mean.device != self.device:
            msg = "posterior and model must be on the same device."
            raise ValueError(msg)
        if not torch.equal(
            posterior.loading.loading_mask, self._prior_buffers.loading_mask
        ):
            msg = "posterior and model must have identical loading masks."
            raise ValueError(msg)

        # Construct every new buffer before replacing the existing posterior.
        # A validation or allocation failure therefore leaves the model unchanged.
        posterior_buffers = _ObservationPosteriorBuffers(posterior)
        self._posterior_buffers = posterior_buffers
