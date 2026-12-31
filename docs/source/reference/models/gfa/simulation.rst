.. _gfa_simulation:

Simulation
==========

:mod:`latents.gfa.simulation`

.. automodule:: latents.gfa.simulation
   :no-members:

.. currentmodule:: latents.gfa.simulation

Simulation recipes describe how to generate reproducible synthetic GFA datasets.
Simulation results contain both the generated observations and the parameter
samples used to generate them.

.. rubric:: Configuration and results

.. autosummary::
   :nosignatures:

   GFASimulationConfiguration
   GFASimulationResult

.. rubric:: Generate data

.. autosummary::
   :nosignatures:

   simulate

.. rubric:: Persistence

.. autosummary::
   :nosignatures:

   save_simulation_result
   save_simulation_recipe
   load_simulation_result
   load_simulation_recipe

----

.. autoclass:: GFASimulationConfiguration
   :no-members:

.. autoclass:: GFASimulationResult
   :no-members:

.. autofunction:: simulate

.. autofunction:: save_simulation_result

.. autofunction:: save_simulation_recipe

.. autofunction:: load_simulation_result

.. autofunction:: load_simulation_recipe
