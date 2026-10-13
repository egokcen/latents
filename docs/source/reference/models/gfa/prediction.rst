.. _gfa_prediction:

Prediction
==========

:mod:`latents.gfa.prediction`

.. automodule:: latents.gfa.prediction
   :no-members:

.. currentmodule:: latents.gfa.prediction

Prediction functions infer one observation group from other available groups.
Prediction groups may differ from the structural groups used to fit the model.

.. rubric:: Results

.. autosummary::
   :nosignatures:

   PredictionMetrics

.. rubric:: Prediction

.. autosummary::
   :nosignatures:

   predict_group
   predict_leave_group_out

.. rubric:: Evaluation

.. autosummary::
   :nosignatures:

   prediction_metrics
   leave_group_out_predictive_performance

----

.. autoclass:: PredictionMetrics
   :no-members:

.. autofunction:: predict_group

.. autofunction:: predict_leave_group_out

.. autofunction:: prediction_metrics

.. autofunction:: leave_group_out_predictive_performance
