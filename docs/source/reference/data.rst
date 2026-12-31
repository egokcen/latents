.. _data:

Data layout
===========

:mod:`latents.data`

.. automodule:: latents.data
   :no-members:

.. currentmodule:: latents.data

Group layouts describe how contiguous observation dimensions form groups. The
same metadata can split any feature-last tensor without copying its data.

----

.. autoclass:: GroupLayout
   :members:
   :exclude-members: dims, names
