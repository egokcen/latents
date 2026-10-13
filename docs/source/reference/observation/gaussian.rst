.. _observation_gaussian:

Gaussian observations
=====================

:mod:`latents.observation.gaussian`

.. automodule:: latents.observation.gaussian
   :no-members:

.. currentmodule:: latents.observation.gaussian

Gaussian observation models map latent variables through a loading matrix and
add an offset and independent Gaussian noise.

.. rubric:: Prior and posterior distributions

.. autosummary::
   :nosignatures:

   BayesianGaussianObservationPrior
   BayesianGaussianObservationPosterior
   GaussianLoadingPosterior

.. rubric:: Parameters and samples

.. autosummary::
   :nosignatures:

   GaussianObservationParams
   BayesianGaussianObservationSample

.. rubric:: Conditional likelihood

.. autosummary::
   :nosignatures:

   conditional_mean
   conditional_distribution
   sample_observations

.. rubric:: Simulation control

.. autosummary::
   :nosignatures:

   adjust_signal_to_noise_ratio

----

.. autoclass:: BayesianGaussianObservationPrior
   :members:
   :exclude-members: group_layout, ard_shape, ard_rate, offset_precision, noise_precision_shape, noise_precision_rate, loading_mask

.. autoclass:: BayesianGaussianObservationPosterior
   :members:
   :exclude-members: loading, ard, offset, noise_precision

.. autoclass:: GaussianLoadingPosterior
   :members:
   :exclude-members: group_layout, mean, covariance_factor, loading_mask

.. autoclass:: GaussianObservationParams
   :members:
   :exclude-members: loading, offset, noise_precision

.. autoclass:: BayesianGaussianObservationSample
   :members:
   :exclude-members: group_layout, params, ard, loading_mask

.. autofunction:: conditional_mean

.. autofunction:: conditional_distribution

.. autofunction:: sample_observations

.. autofunction:: adjust_signal_to_noise_ratio
