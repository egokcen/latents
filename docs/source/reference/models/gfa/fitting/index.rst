.. _gfa_fitting:

Fitting and inference
=====================

The high-level :meth:`~latents.gfa.GFAModel.fit` method uses coordinate ascent
variational inference (CAVI) by default. The fitting interface separates solver
policy, fit results, lifecycle callbacks, and resumable checkpoints.

Ordinary fitting
----------------

.. toctree::
   :maxdepth: 1

   Solvers <solvers>
   Fit results <results>
   Callbacks <callbacks>
   Checkpoints <checkpoint>

Advanced interfaces
-------------------

These interfaces support custom initialization, solver research, and direct
composition of differentiable numerical operations.

.. toctree::
   :maxdepth: 1

   Variational state <variational>
   Initialization <initialization>
   Functional interface <functional>
