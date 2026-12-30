.. _gfa_fitting_solvers:

Solvers
========

:mod:`latents.gfa.fitting.solvers`

.. automodule:: latents.gfa.fitting.solvers
   :no-members:

.. currentmodule:: latents.gfa.fitting.solvers

The coordinate ascent variational inference (CAVI) solver controls convergence
and numerical settings. Its returned state includes fit diagnostics and the
information needed to continue an unfinished fit.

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
   :exclude-members: max_iterations, relative_tolerance, absolute_tolerance, minimum_private_variance_fraction, execution

.. autoclass:: GFACAVIConfiguration
   :no-members:

.. autoclass:: GFACAVISolverState
   :no-members:
