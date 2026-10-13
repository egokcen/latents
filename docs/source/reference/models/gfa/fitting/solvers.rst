.. _gfa_fitting_solvers:

Solvers
========

:mod:`latents.gfa.fitting.solvers`

.. automodule:: latents.gfa.fitting.solvers
   :no-members:

.. currentmodule:: latents.gfa.fitting.solvers

The CAVI solver controls convergence and numerical policy. Its returned state
contains the complete information needed for diagnostics or seamless
continuation.

.. rubric:: Solver

.. autosummary::
   :nosignatures:

   CAVI

.. rubric:: Configuration and state

.. autosummary::
   :nosignatures:

   GFACAVIConfiguration
   GFACAVISolverState

----

.. autoclass:: CAVI
   :members: configuration, solve
   :exclude-members: max_iterations, relative_tolerance, absolute_tolerance, minimum_private_variance_fraction

.. autoclass:: GFACAVIConfiguration
   :no-members:

.. autoclass:: GFACAVISolverState
   :no-members:
