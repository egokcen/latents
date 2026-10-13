.. _distributions:

Probability distributions
=========================

:mod:`latents.distributions`

.. automodule:: latents.distributions
   :no-members:

.. currentmodule:: latents.distributions

The posterior objects expose common moments and support ordinary or
reparameterized sampling.

.. rubric:: Gaussian posteriors

.. autosummary::
   :nosignatures:

   DiagonalGaussianPosterior
   FullCovarianceGaussianPosterior

.. rubric:: Gamma posterior

.. autosummary::
   :nosignatures:

   GammaPosterior

----

.. autoclass:: DiagonalGaussianPosterior
   :members:
   :exclude-members: mean, std

.. autoclass:: FullCovarianceGaussianPosterior
   :members:
   :exclude-members: mean, covariance_cholesky

.. autoclass:: GammaPosterior
   :members:
   :exclude-members: shape, rate
