.. _state_static:

Static latent states
====================

:mod:`latents.state`

.. automodule:: latents.state
   :no-members:

.. currentmodule:: latents.state

Static latent variables are independent across data samples. Their posterior
means vary by sample while their posterior covariance is shared.

.. rubric:: Prior and posterior

.. autosummary::
   :nosignatures:

   StaticLatentPrior
   StaticLatentPosterior

----

.. autoclass:: StaticLatentPrior
   :members:

.. autoclass:: StaticLatentPosterior
   :members:
   :inherited-members:
   :exclude-members: mean, covariance_cholesky
