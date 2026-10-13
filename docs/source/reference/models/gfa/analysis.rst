.. _gfa_analysis:

Analysis
========

:mod:`latents.gfa.analysis`

.. automodule:: latents.gfa.analysis
   :no-members:

.. currentmodule:: latents.gfa.analysis

Analysis functions summarize the fitted observation posterior without modifying
the model. They quantify signal strength, latent-variable relevance, and the
dimensionality shared across observation groups.

.. rubric:: Results

.. autosummary::
   :nosignatures:

   DimensionalityResult
   PairwiseDimensionalityResult

.. rubric:: Variance and signal

.. autosummary::
   :nosignatures:

   group_noise_variance
   signal_to_noise_ratio
   shared_variance_fraction
   total_variance_fraction

.. rubric:: Dimensionality

.. autosummary::
   :nosignatures:

   analyze_dimensionality
   analyze_pairwise_dimensionality
   significant_latent_mask

----

.. autoclass:: DimensionalityResult
   :no-members:

.. autoclass:: PairwiseDimensionalityResult
   :no-members:

.. autofunction:: group_noise_variance

.. autofunction:: signal_to_noise_ratio

.. autofunction:: shared_variance_fraction

.. autofunction:: total_variance_fraction

.. autofunction:: analyze_dimensionality

.. autofunction:: analyze_pairwise_dimensionality

.. autofunction:: significant_latent_mask
