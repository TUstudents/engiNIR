enginir.modeling
================

.. automodule:: enginir.modeling
   :no-members:

.. automodule:: enginir.modeling._service
   :no-members:

The fixed modeling semantics of a calibration set (pixels as the data points of the fit, ROI
groups for validation, ROI-mean reporting) are listed in
:class:`enginir.project.CalibrationSet`.

.. autofunction:: enginir.modeling.build_calibration_set

.. autofunction:: enginir.modeling.plan_calibration_set

.. autofunction:: enginir.modeling.fit_model

.. autofunction:: enginir.modeling.stored_hyperparameters

.. autofunction:: enginir.modeling.aggregate_calibration_set_predictions

.. autofunction:: enginir.modeling.roi_to_input_contract

.. autofunction:: enginir.modeling.roi_spectrum_summaries

.. autofunction:: enginir.modeling.class_report

.. autoclass:: enginir.modeling.ClassReport
   :members:

.. autoclass:: enginir.modeling.PermutationTest
   :no-members:

.. autoclass:: enginir.modeling.CvAnova
   :no-members:

.. autoclass:: enginir.modeling.JackKnife
   :no-members:

.. autofunction:: enginir.modeling.propose_bands

.. autofunction:: enginir.modeling.fold_warnings

.. autofunction:: enginir.modeling.predicted_fold_warnings

.. autofunction:: enginir.modeling.fold_warning_text

.. autoclass:: enginir.modeling.BandProposal
   :no-members:

.. autoclass:: enginir.modeling.BandStep
   :no-members:

.. autoclass:: enginir.modeling.BandProposalCancelledError
   :no-members:

.. autoclass:: enginir.modeling.FitCancelledError
   :no-members:

.. autoclass:: enginir.modeling.RoiSpectrumSummary
   :no-members:

.. autoclass:: enginir.modeling.CalibrationSetData
   :members:

.. autoclass:: enginir.modeling.ModelResult
   :members:

The saved ``prediction_model`` artifact holds ``coef_`` and ``intercept_`` of
the fitted model (``y = X @ coef_ + intercept_`` on preprocessed
spectra in the model's signal), the wavelengths, the target name and, for MSC/EMSC
recipes, the fitted preprocessing state.
