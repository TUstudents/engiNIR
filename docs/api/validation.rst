enginir.validation
==================

.. automodule:: enginir.validation
   :no-members:

Metrics
-------

.. autofunction:: enginir.validation.rmsec
.. autofunction:: enginir.validation.rmsecv
.. autofunction:: enginir.validation.rmsep
.. autofunction:: enginir.validation.bias
.. autofunction:: enginir.validation.sep
.. autofunction:: enginir.validation.r2_score
.. autofunction:: enginir.validation.rpd
.. autofunction:: enginir.validation.rpiq
.. autofunction:: enginir.validation.metrics_report

Cross-validation
----------------

.. autofunction:: enginir.validation.cross_validate
.. autoclass:: enginir.validation.RoundRobinGroups
   :members:
.. autofunction:: enginir.validation.kennard_stone
.. autodata:: enginir.validation.DEFAULT_GROUPED_N_SPLITS

Aggregation
-----------

.. autofunction:: enginir.validation.aggregate_regression_predictions

Number of components
--------------------

.. autofunction:: enginir.validation.choose_components

.. autodata:: enginir.validation.COMPONENT_CHOICE_RULES

.. autofunction:: enginir.validation.guarded_choice

.. autofunction:: enginir.validation.noise_components

.. autofunction:: enginir.validation.structure_ceiling

Outlier detection
-----------------

.. autofunction:: enginir.validation.leverage_outliers
.. autofunction:: enginir.validation.hotelling_t2
.. autofunction:: enginir.validation.spectral_outliers
.. autofunction:: enginir.validation.dmodx
.. autofunction:: enginir.validation.dmodx_limit
.. autofunction:: enginir.validation.dmodx_level
.. autodata:: enginir.validation.LIMIT_LEVEL
.. autofunction:: enginir.validation.modelling_power
.. autofunction:: enginir.validation.outliers.modelling_power_from_sums
.. autofunction:: enginir.validation.outliers.dmodx_from_row_ss
