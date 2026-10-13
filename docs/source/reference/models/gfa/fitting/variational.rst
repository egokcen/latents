.. _gfa_fitting_variational:

Variational state
=================

:mod:`latents.gfa.fitting.variational`

.. automodule:: latents.gfa.fitting.variational
   :no-members:

.. currentmodule:: latents.gfa.fitting.variational

The variational state contains one complete mathematical iterate: the shared
observation-model posterior and the data-specific latent-variable posterior.
Execution metadata belongs to the solver state instead.

----

.. autoclass:: GFAVariationalState
   :members:
   :exclude-members: observation_posterior, latent_posterior
