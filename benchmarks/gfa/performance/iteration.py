"""Bind and run the numerical iterations timed by performance studies."""

from collections.abc import Callable
from functools import partial

import torch

from latents.gfa.fitting._variational_parameters import GFAVariationalParameters
from latents.gfa.fitting.solvers.cavi import _cavi_step_and_elbo
from latents.observation.gaussian import BayesianGaussianObservationPrior

NumericalIteration = Callable[
    [GFAVariationalParameters], tuple[GFAVariationalParameters, torch.Tensor]
]


def bind_numerical_iteration(
    observations: torch.Tensor,
    prior: BayesianGaussianObservationPrior,
    private_variance_fraction: float,
    *,
    compiled: bool = False,
) -> NumericalIteration:
    """Bind the arguments held fixed across iterations of a dense fit.

    Parameters
    ----------
    observations : Tensor
        Data with shape `(n_samples, observation_dim)`.
    prior : BayesianGaussianObservationPrior
        Fitting prior with all loadings active.
    private_variance_fraction : float
        Fraction of each feature's sample variance used as a noise-variance floor.
    compiled : bool, default False
        Compile the parameter update and objective calculation together, as in
        the coordinate ascent variational inference solver.

    Returns
    -------
    NumericalIteration
        Callable that takes the current variational parameters and returns the
        updated parameters and evidence lower bound.
    """
    # Match the solver's noise-variance floor for each observed feature.
    minimum_private_variance = (
        private_variance_fraction * observations.var(dim=0)
    ).clamp_min(torch.finfo(observations.dtype).eps)
    step_and_elbo = (
        torch.compile(_cavi_step_and_elbo, fullgraph=True)
        if compiled
        else _cavi_step_and_elbo
    )
    return partial(
        step_and_elbo,
        observations,
        prior_ard_shape=prior.ard_shape,
        prior_ard_rate=prior.ard_rate,
        prior_offset_precision=prior.offset_precision,
        prior_noise_precision_shape=prior.noise_precision_shape,
        prior_noise_precision_rate=prior.noise_precision_rate,
        group_dims=prior.group_layout.dims,
        # All loadings are active, so use the solver's dense path.
        loading_mask=None,
        minimum_private_variance=minimum_private_variance,
    )


def run_iteration_block(
    iteration: NumericalIteration,
    parameters: GFAVariationalParameters,
    n_iterations: int,
) -> tuple[GFAVariationalParameters, torch.Tensor]:
    """Run consecutive numerical iterations.

    Parameters
    ----------
    iteration : NumericalIteration
        Update and objective calculation for one iteration.
    parameters : GFAVariationalParameters
        Variational parameters at the beginning of the block.
    n_iterations : int
        Positive number of iterations to run.

    Returns
    -------
    GFAVariationalParameters
        Updated variational parameters at the end of the block.
    Tensor
        Scalar evidence lower bound after the final iteration.
    """
    for _ in range(n_iterations):
        parameters, elbo = iteration(parameters)
    return parameters, elbo
