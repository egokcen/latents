.. _gfa_callbacks:

Callbacks
=========

:mod:`latents.gfa.callbacks`

.. automodule:: latents.gfa.callbacks
   :no-members:

.. currentmodule:: latents.gfa.callbacks

Callbacks observe solver lifecycle events without changing the mathematical
updates. Built-in callbacks provide progress reporting, structured logging, and
checkpoint persistence.

.. rubric:: Built-in callbacks

.. autosummary::
   :nosignatures:

   ProgressCallback
   LoggingCallback
   CheckpointCallback

.. rubric:: Extension interface

.. autosummary::
   :nosignatures:

   GFACAVICallback
   GFACAVICallbackContext

----

.. autoclass:: ProgressCallback
   :no-members:

.. autoclass:: LoggingCallback
   :no-members:

.. autoclass:: CheckpointCallback
   :no-members:

.. autoclass:: GFACAVICallback
   :members:

.. autoclass:: GFACAVICallbackContext(...)
   :no-members:
