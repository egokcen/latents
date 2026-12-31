.. _gfa_fitting_checkpoint:

Checkpoints
===========

:mod:`latents.gfa.fitting.checkpoint`

.. automodule:: latents.gfa.fitting.checkpoint
   :no-members:

.. currentmodule:: latents.gfa.fitting.checkpoint

A checkpoint combines the observation prior with the complete solver state.
Use :class:`~latents.gfa.callbacks.CheckpointCallback` to save checkpoints
automatically during fitting.

----

.. autoclass:: GFACAVICheckpoint
   :members: save, load
   :exclude-members: observation_prior, solver_state
