"""Model storage for group factor analysis."""

import os
from collections.abc import Sequence
from typing import Self

import torch
from torch import nn

from latents.data import GroupLayout
from latents.distributions import DiagonalGaussianPosterior, GammaPosterior
from latents.gfa.analysis import DimensionalityResult
from latents.gfa.callbacks import GFACAVICallback
from latents.gfa.fitting.result import GFAFitResult
from latents.gfa.fitting.solvers import CAVI, GFACAVISolverState
from latents.gfa.fitting.variational import GFAVariationalState
from latents.gfa.functional import infer_latent_posterior
from latents.gfa.model._serialization import load_gfa_model, save_gfa_model
from latents.observation.gaussian import (
    BayesianGaussianObservationPosterior,
    BayesianGaussianObservationPrior,
    GaussianLoadingPosterior,
)
from latents.state import StaticLatentPosterior

# Near-zero hyperparameters minimize the prior's influence during fitting.
_DEFAULT_PRIOR_HYPERPARAMETER = 1e-12


def _buffer_copy(tensor: torch.Tensor) -> torch.Tensor:
    """Return a detached copy for a model-owned buffer."""
    return tensor.detach().clone()


def _compact_loading_posterior(
    loading: GaussianLoadingPosterior,
    retained_indices: torch.Tensor,
) -> GaussianLoadingPosterior:
    """Marginalize a loading posterior to retained latent variables."""
    loading_mask = loading.loading_mask.index_select(-1, retained_indices)
    covariance = loading.covariance.index_select(-2, retained_indices).index_select(
        -1,
        retained_indices,
    )
    covariance = 0.5 * (covariance + covariance.mT)

    # Expand the retained structural mask over observation rows, then both
    # covariance axes: (n_groups, retained_dim) ->
    # (observation_dim, retained_dim, retained_dim).
    observation_mask = torch.cat(
        tuple(
            loading_mask[group_index].expand(group_dim, -1)
            for group_index, group_dim in enumerate(loading.group_layout.dims)
        ),
        dim=0,
    )
    covariance_mask = observation_mask.unsqueeze(-1) & observation_mask.unsqueeze(-2)

    # Exact structural zeros make some row-wise covariances singular. An identity
    # block on inactive coordinates permits a batched Cholesky factorization. The
    # posterior constructor removes that artificial block from the returned factor.
    covariance_for_factorization = torch.where(
        covariance_mask,
        covariance,
        torch.zeros_like(covariance),
    ) + torch.diag_embed((~observation_mask).to(dtype=covariance.dtype))
    covariance_factor = torch.linalg.cholesky(covariance_for_factorization)

    return GaussianLoadingPosterior(
        group_layout=loading.group_layout,
        mean=loading.mean.index_select(-1, retained_indices),
        covariance_factor=covariance_factor,
        loading_mask=loading_mask,
    )


def _compact_prior(
    prior: BayesianGaussianObservationPrior,
    retained_indices: torch.Tensor,
) -> BayesianGaussianObservationPrior:
    """Select retained latent-variable parameters from an observation prior."""
    return BayesianGaussianObservationPrior(
        group_layout=prior.group_layout,
        ard_shape=prior.ard_shape.index_select(-1, retained_indices),
        ard_rate=prior.ard_rate.index_select(-1, retained_indices),
        offset_precision=prior.offset_precision,
        noise_precision_shape=prior.noise_precision_shape,
        noise_precision_rate=prior.noise_precision_rate,
        loading_mask=prior.loading_mask.index_select(-1, retained_indices),
    )


def _compact_posterior(
    posterior: BayesianGaussianObservationPosterior,
    retained_indices: torch.Tensor,
) -> BayesianGaussianObservationPosterior:
    """Marginalize an observation posterior to retained latent variables."""
    return BayesianGaussianObservationPosterior(
        loading=_compact_loading_posterior(posterior.loading, retained_indices),
        ard=GammaPosterior(
            shape=posterior.ard.shape.index_select(-1, retained_indices),
            rate=posterior.ard.rate.index_select(-1, retained_indices),
        ),
        offset=posterior.offset,
        noise_precision=posterior.noise_precision,
    )


class _ObservationPriorBuffers(nn.Module):
    """Register a Bayesian Gaussian observation prior as module buffers."""

    def __init__(self, prior: BayesianGaussianObservationPrior) -> None:
        super().__init__()
        self.group_layout = prior.group_layout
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
            group_layout=self.group_layout,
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
        self.group_layout = posterior.group_layout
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
                group_layout=self.group_layout,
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
    """Store a group factor analysis (GFA) model.

    Parameters
    ----------
    group_layout : GroupLayout or tuple of int
        Contiguous observation-group layout or the dimensionality of each group.
    latent_dim : int
        Initial latent dimensionality.
    dtype : torch.dtype, default torch.float64
        Floating-point dtype of the model tensors.
    device : torch.device or str or None, default None
        Device of the model tensors. `None` uses PyTorch's default device.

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
        If a constructor argument has an incompatible type.
    ValueError
        If `group_layout` or `latent_dim` is invalid.

    Examples
    --------
    Construct a model with the default homogeneous prior:

    >>> model = GFAModel(group_layout=(4, 6), latent_dim=3)

    Use :meth:`from_prior` for complete prior customization.

    Notes
    -----
    The model stores only the fitted observation posterior. A training-data
    latent posterior belongs to the fit result rather than the persistent model.
    """

    def __init__(
        self,
        group_layout: GroupLayout | tuple[int, ...],
        latent_dim: int,
        *,
        dtype: torch.dtype = torch.float64,
        device: torch.device | str | None = None,
    ) -> None:
        super().__init__()
        if isinstance(group_layout, tuple):
            group_layout = GroupLayout(group_layout)
        elif not isinstance(group_layout, GroupLayout):
            msg = "group_layout must be a GroupLayout object or tuple of integers."
            raise TypeError(msg)

        prior = BayesianGaussianObservationPrior.homogeneous(
            group_layout=group_layout,
            latent_dim=latent_dim,
            ard_shape=_DEFAULT_PRIOR_HYPERPARAMETER,
            ard_rate=_DEFAULT_PRIOR_HYPERPARAMETER,
            offset_precision=_DEFAULT_PRIOR_HYPERPARAMETER,
            noise_precision_shape=_DEFAULT_PRIOR_HYPERPARAMETER,
            noise_precision_rate=_DEFAULT_PRIOR_HYPERPARAMETER,
            dtype=dtype,
            device=device,
        )
        self._initialize_model_buffers(prior)

    @classmethod
    def from_prior(cls, prior: BayesianGaussianObservationPrior) -> Self:
        """Construct a model from a fully specified observation prior.

        Parameters
        ----------
        prior : BayesianGaussianObservationPrior
            Fixed observation-model prior. The model takes an independent copy
            of its tensors and registers them as persistent buffers.

        Returns
        -------
        GFAModel
            Model containing the supplied prior and no fitted posterior.

        Raises
        ------
        TypeError
            If `prior` has an incompatible type.
        """
        if not isinstance(prior, BayesianGaussianObservationPrior):
            msg = "prior must be a BayesianGaussianObservationPrior."
            raise TypeError(msg)

        # Alternate construction bypasses the simple homogeneous-prior constructor.
        model = cls.__new__(cls)
        nn.Module.__init__(model)
        model._initialize_model_buffers(prior)
        return model

    def _initialize_model_buffers(
        self,
        prior: BayesianGaussianObservationPrior,
    ) -> None:
        """Initialize the prior buffers and mark the model as unfitted."""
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
    def group_layout(self) -> GroupLayout:
        """Contiguous observation-group layout."""
        return self._prior_buffers.group_layout

    @property
    def observation_dim(self) -> int:
        """Dimensionality of the observation space."""
        return self.group_layout.dim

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
        solver: CAVI | None = None,
        seed: int | None = None,
        generator: torch.Generator | None = None,
        initial: GFAVariationalState | None = None,
        resume: GFACAVISolverState | None = None,
        callbacks: Sequence[GFACAVICallback] = (),
    ) -> GFAFitResult:
        """Fit the model from an initialization, warm start, or continuation.

        Parameters
        ----------
        observations : Tensor of float, shape (n_samples, observation_dim)
            Finite, feature-last observations with at least two samples.
        solver : CAVI or None, default None
            Inference solver used to estimate the model posterior. `None`
            constructs :class:`~latents.gfa.fitting.solvers.CAVI` with its
            default configuration.
        seed : int or None, default None
            Seed for fresh random initialization. A fixed seed uses a local
            generator without changing PyTorch's global generator. `None` uses
            `generator` when supplied, otherwise PyTorch's default generator.
        generator : torch.Generator or None, default None
            Generator used for fresh random initialization. This option allows
            callers to manage and reuse a PyTorch random stream directly. It is
            mutually exclusive with `seed`.
        initial : GFAVariationalState or None, default None
            Complete initial variational posterior. Providing one starts a new
            fit history and convergence baseline. A warm start is mutually
            exclusive with `seed`, `generator`, and `resume`.
        resume : GFACAVISolverState or None, default None
            Solver state from an unfinished fit. Supply the original observations
            and keep the same solver settings except for `max_iterations`, which
            must exceed the number of completed iterations. A continuation is
            mutually exclusive with `seed`, `generator`, and `initial`.
        callbacks : sequence of GFACAVICallback, default ()
            Lifecycle callbacks passed to the solver in the supplied order.

        Returns
        -------
        GFAFitResult
            Fit diagnostics and posterior over the training latent variables.

        Raises
        ------
        TypeError
            If `solver`, `seed`, `generator`, or a solver input has an
            incompatible type.
        ValueError
            If random initialization options are combined or supplied for a
            warm start or continuation, or if the observations, prior, or
            initial posterior are incompatible.
        FloatingPointError
            If fitting produces a non-finite numerical quantity.

        Notes
        -----
        The model is updated only after fitting and result construction succeed.
        A failed or interrupted fit preserves any existing fitted posterior.
        A `KeyboardInterrupt` propagates to the caller. Use
        :class:`~latents.gfa.callbacks.CheckpointCallback` to save progress
        during fitting.
        """
        if solver is None:
            solver = CAVI()
        elif not isinstance(solver, CAVI):
            msg = "solver must be a CAVI object."
            raise TypeError(msg)
        if seed is not None and type(seed) is not int:
            msg = "seed must be an integer or None."
            raise TypeError(msg)
        if generator is not None and not isinstance(generator, torch.Generator):
            msg = "generator must be a torch.Generator object or None."
            raise TypeError(msg)
        if seed is not None and generator is not None:
            msg = "seed and generator are mutually exclusive."
            raise ValueError(msg)
        if (seed is not None or generator is not None) and (
            initial is not None or resume is not None
        ):
            msg = "seed and generator are only used for fresh initialization."
            raise ValueError(msg)
        if seed is not None:
            generator = torch.Generator(device=self.device).manual_seed(seed)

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
        return infer_latent_posterior(observations, self.observation_posterior)

    def compact(self, *, dimensionality: DimensionalityResult) -> Self:
        """Return a fitted model containing only significant latent variables.

        Parameters
        ----------
        dimensionality : DimensionalityResult
            Analysis of this model's fitted observation posterior. A latent
            variable is retained when it is significant in at least one group.

        Returns
        -------
        GFAModel
            Independent fitted model with the retained latent variables.

        Raises
        ------
        RuntimeError
            If the model has not been fitted.
        TypeError
            If `dimensionality` has an incompatible type.
        ValueError
            If the analysis shape, dtype, or device is incompatible with the
            model, or if no latent variables are significant.

        Notes
        -----
        Compaction removes whole latent variables. It preserves every loading
        block and structural constraint associated with a retained variable;
        groupwise insignificance does not introduce new exact zeros.
        """
        if not self.is_fitted:
            msg = "GFAModel must be fitted before compaction."
            raise RuntimeError(msg)
        if not isinstance(dimensionality, DimensionalityResult):
            msg = "dimensionality must be a DimensionalityResult."
            raise TypeError(msg)
        if dimensionality.group_layout != self.group_layout:
            msg = "dimensionality and model must have identical group layouts."
            raise ValueError(msg)

        expected_shape = (self.group_layout.n_groups, self.latent_dim)
        if dimensionality.significant_latent_mask.shape != expected_shape:
            msg = (
                "dimensionality and model must have identical group and latent "
                "dimensions."
            )
            raise ValueError(msg)
        if dimensionality.shared_variance.dtype != self.dtype:
            msg = "dimensionality and model must have identical dtypes."
            raise ValueError(msg)
        if dimensionality.shared_variance.device != self.device:
            msg = "dimensionality and model must be on the same device."
            raise ValueError(msg)

        retained_mask = dimensionality.significant_latent_mask.any(dim=0)
        retained_indices = retained_mask.nonzero().flatten()
        if retained_indices.numel() == 0:
            msg = "Compaction requires at least one significant latent variable."
            raise ValueError(msg)

        compacted_prior = _compact_prior(self.prior, retained_indices)
        compacted_posterior = _compact_posterior(
            self.observation_posterior,
            retained_indices,
        )
        compacted_model = type(self).from_prior(compacted_prior)
        compacted_model._set_observation_posterior(compacted_posterior)
        return compacted_model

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
        model = cls.from_prior(prior)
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
        if posterior.group_layout != self.group_layout:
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
