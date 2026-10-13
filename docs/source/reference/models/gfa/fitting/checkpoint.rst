.. _gfa_fitting_checkpoint:

Checkpoints
===========

:mod:`latents.gfa.fitting.checkpoint`

.. automodule:: latents.gfa.fitting.checkpoint
   :no-members:

.. currentmodule:: latents.gfa.fitting.checkpoint

A checkpoint combines the fixed observation-model prior with complete solver
state. It supports seamless continuation from the latest completed iteration.

----

.. autoclass:: GFACAVICheckpoint
   :members: save, load
   :exclude-members: observation_prior, solver_state
