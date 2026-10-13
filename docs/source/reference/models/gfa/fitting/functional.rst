.. _gfa_functional:

Functional interface
====================

:mod:`latents.gfa.functional`

.. automodule:: latents.gfa.functional
   :no-members:

.. currentmodule:: latents.gfa.functional

These stateless tensor operations expose latent-variable inference, individual
CAVI updates, and evidence lower bound (ELBO) evaluation. They support advanced
inference workflows that require direct composition or automatic
differentiation.

.. rubric:: Latent-variable inference

.. autosummary::
   :nosignatures:

   infer_latent_posterior

.. rubric:: Coordinate updates

.. autosummary::
   :nosignatures:

   update_loading_posterior
   update_ard_posterior
   update_offset_posterior
   update_noise_precision_posterior
   gfa_cavi_step

.. rubric:: Objective

.. autosummary::
   :nosignatures:

   gfa_elbo

----

.. autofunction:: infer_latent_posterior

.. autofunction:: update_loading_posterior

.. autofunction:: update_ard_posterior

.. autofunction:: update_offset_posterior

.. autofunction:: update_noise_precision_posterior

.. autofunction:: gfa_cavi_step

.. autofunction:: gfa_elbo
