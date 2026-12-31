.. _gfa_fitting_results:

Fit results
===========

:mod:`latents.gfa.fitting.result`

.. automodule:: latents.gfa.fitting.result
   :no-members:

.. currentmodule:: latents.gfa.fitting.result

Fit results separate the objective history, termination diagnostics, and
training-data latent posterior from the fitted model parameters.

.. rubric:: Classes

.. autosummary::
   :nosignatures:

   GFAFitResult
   GFAFitHistory
   GFAFitStatus

----

.. autoclass:: GFAFitResult
   :no-members:

.. autoclass:: GFAFitHistory
   :no-members:

.. autoclass:: GFAFitStatus
   :members: converged
   :exclude-members: completed_iterations, stop_reason, elbo_decreased, private_variance_floor_applied
