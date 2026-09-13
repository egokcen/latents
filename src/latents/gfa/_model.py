"""Model storage for Group Factor Analysis."""

import os
from collections.abc import Sequence
from typing import Self

import torch
from torch import nn

from latents.data import GroupLayout
from latents.distributions import DiagonalGaussianPosterior, GammaPosterior
from latents.gfa._results import GFAFitResult
from latents.gfa._serialization import load_gfa_model, save_gfa_model
from latents.gfa.callbacks import GFACAVICallback
from latents.gfa.functional import update_latent_posterior
from latents.gfa.solvers import CAVI, GFACAVISolverState
from latents.gfa.variational import GFAVariationalState
from latents.observation.gaussian import (
    BayesianGaussianObservationPosterior,
    BayesianGaussianObservationPrior,
    GaussianLoadingPosterior,
)
from latents.state import StaticLatentPosterior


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

    def fit(
        self,
        observations: torch.Tensor,
        *,
        solver: CAVI,
        generator: torch.Generator | None = None,
        initial: GFAVariationalState | None = None,
        resume: GFACAVISolverState | None = None,
        callbacks: Sequence[GFACAVICallback] = (),
    ) -> GFAFitResult:
        """Fit the model from an initialization, warm start, or continuation.

        Parameters
        ----------
        observations : Tensor of float, shape (n_samples, observation_dim)
            Feature-last static observations.
        solver : CAVI
            Coordinate ascent variational inference solver configuration.
        generator : torch.Generator or None, default None
            Generator used for fresh initialization. Unused for a warm start.
        initial : GFAVariationalState or None, default None
            Complete initial variational posterior. Providing one starts a new
            fit history and convergence baseline.
        resume : GFACAVISolverState or None, default None
            Solver state for seamless continuation. It preserves fit history,
            convergence information, diagnostics, and numerical policy. A
            continuation is mutually exclusive with `initial` and `generator`.
        callbacks : sequence of GFACAVICallback, default ()
            Lifecycle callbacks passed to the solver in the supplied order.

        Returns
        -------
        GFAFitResult
            Fit diagnostics and posterior over the training latent variables.

        Raises
        ------
        TypeError
            If `solver` has an incompatible type, or solver inputs have
            incompatible types.
        ValueError
            If the observations, prior, or initial posterior are incompatible.
        FloatingPointError
            If fitting produces a non-finite numerical quantity.

        Notes
        -----
        The model is updated only after fitting and result construction succeed.
        A failed fit therefore preserves any existing fitted posterior.
        """
        if not isinstance(solver, CAVI):
            msg = "solver must be a CAVI object."
            raise TypeError(msg)

        solver_state = solver.solve(
            observations,
            self.prior,
            generator=generator,
            initial=initial,
            resume=resume,
            callbacks=callbacks,
        )
        fit_result = GFAFitResult(
            history=solver_state.history,
            status=solver_state.status,
            training_posterior=solver_state.variational_state.latent_posterior,
        )
        self._set_observation_posterior(
            solver_state.variational_state.observation_posterior
        )
        return fit_result

    def forward(self, observations: torch.Tensor) -> torch.Tensor:
        """Return posterior latent means for new observations.

        Parameters
        ----------
        observations : Tensor of float, shape (n_samples, observation_dim)
            Feature-last static observations.

        Returns
        -------
        Tensor of float, shape (n_samples, latent_dim)
            Posterior mean of each sample's latent variables.

        Raises
        ------
        RuntimeError
            If the model has not been fitted.
        TypeError
            If `observations` is not a floating-point tensor.
        ValueError
            If the observation shape, dtype, or device is incompatible with
            the fitted model.

        Notes
        -----
        Fitted parameters are fixed buffers. This method does not disable
        gradient tracking, so its result remains differentiable with respect
        to `observations`.
        """
        return self.posterior(observations).mean

    def posterior(self, observations: torch.Tensor) -> StaticLatentPosterior:
        """Infer the full latent posterior for new observations.

        Parameters
        ----------
        observations : Tensor of float, shape (n_samples, observation_dim)
            Feature-last static observations.

        Returns
        -------
        StaticLatentPosterior
            Posterior means and shared covariance for the latent variables.

        Raises
        ------
        RuntimeError
            If the model has not been fitted.
        TypeError
            If `observations` is not a floating-point tensor.
        ValueError
            If the observation shape, dtype, or device is incompatible with
            the fitted model.

        Notes
        -----
        The returned posterior is data-specific and is not stored on the model.
        The posterior mean remains differentiable with respect to `observations`
        when gradient tracking is enabled.
        """
        return update_latent_posterior(observations, self.observation_posterior)

    def save(self, path: str | os.PathLike[str]) -> None:
        """Save the persistent model state in SafeTensors format.

        Parameters
        ----------
        path : str or PathLike
            Destination file. The conventional suffix is `.safetensors`.

        Notes
        -----
        Training latent posteriors, fit diagnostics, and solver execution state
        are not persistent model state and are therefore not saved.
        """
        posterior = self.observation_posterior if self.is_fitted else None
        save_gfa_model(path, self.prior, posterior)

    @classmethod
    def load(
        cls,
        path: str | os.PathLike[str],
        *,
        device: torch.device | str = "cpu",
    ) -> Self:
        """Load a model from a SafeTensors file.

        Parameters
        ----------
        path : str or PathLike
            Saved model file.
        device : torch.device or str, default "cpu"
            Device onto which tensors are loaded.

        Returns
        -------
        GFAModel
            Model with the saved prior and optional fitted posterior.

        Raises
        ------
        ValueError
            If the file schema or model contents are invalid, or `device`
            cannot be interpreted as a PyTorch device.
        """
        prior, posterior = load_gfa_model(path, device=device)
        model = cls(prior)
        if posterior is not None:
            model._set_observation_posterior(posterior)
        return model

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
