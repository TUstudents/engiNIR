Chemometric models
==================

All models follow the scikit-learn estimator API and are usable inside
``sklearn.pipeline.Pipeline``.

Regression
----------

PLSRegression (PLS1 / PLS2)
~~~~~~~~~~~~~~~~~~~~~~~~~~~

Partial Least Squares regression.  PLS1 handles a single response variable;
PLS2 handles multiple responses simultaneously.

.. code-block:: python

   from enginir.models import PLSRegression

   model = PLSRegression(n_components=6)
   model.fit(X_train, y_train)
   y_pred = model.predict(X_test)

   # project into score space
   T = model.transform(X_test)

   # VIP scores: values > 1 indicate above-average importance
   vip = model.vip_scores()

A fitted ``PLSRegression`` also has:

- ``x_mean_`` and ``x_std_`` for the calibration X centering/scaling
- ``y_mean_`` and ``y_std_`` for the calibration Y centering/scaling
- ``coef_`` and ``intercept_`` in raw data units, so that
  ``y = X @ coef_ + intercept_`` (the same contract as :class:`PCR`)

``coef_`` and ``intercept_`` are the values stored in project models
(``models/{id}/artifact_refs/prediction_model``) and replayed for
prediction.

``predict`` and ``transform`` work in the floating dtype of ``X``: float32
spectra give float32 predictions and scores without a float64 copy.

Fitting uses improved kernel PLS: one
chunked pass over the rows builds XᵀX in float64, and every component then
works on that small band × band matrix, with no full copy of X. The model is that of
scikit-learn's NIPALS to floating-point precision.

OPLSRegression (orthogonal PLS)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The same model as a PLS with as many components, turned so that it is easier to read: the first
component holds everything that predicts the target, the others only what varies in the spectra
without predicting it, such as scatter or moisture. It predicts exactly as the PLS; a better
prediction is not to be expected.

.. code-block:: python

   from enginir.models import OPLSRegression

   model = OPLSRegression(n_components=4).fit(X_train, y_train)   # 1 predictive + 3 orthogonal
   model.x_loadings_[:, 0]        # the spectrum of the target
   model.vip_predictive(), model.vip_orthogonal()

PCR (principal component regression)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

PCA followed by ordinary least squares on the retained scores.

.. code-block:: python

   from enginir.models import PCR

   model = PCR(n_components=10)
   model.fit(X_train, y_train)
   y_pred = model.predict(X_test)

The principal components come from the eigendecomposition of XᵀX, which holds every component
down to a millionth of the first one's size (σ_A / σ₁ ≥ 10⁻⁶). A larger number is refused,
naming the number that is possible.

Machine learning models
-----------------------

Thin wrappers around scikit-learn estimators with the same input validation
and logging as the chemometric models. They do not scale the spectra: put a
scaler or scatter correction in front of them in a ``Pipeline`` where the
learner needs it (SVR with an RBF kernel and MLPs usually do). The random
forest and the MLP also classify with ``task="classification"``.

Support Vector Regression::

   from enginir.models import SVRModel
   model = SVRModel(kernel="rbf", C=10, epsilon=0.01)

Random Forest::

   from enginir.models import RandomForestModel
   model = RandomForestModel(n_estimators=200)

Multi-Layer Perceptron::

   from enginir.models import MLPModel
   model = MLPModel(hidden_layer_sizes=(64, 32), max_iter=500)

   # classification: is_classifier(model) is True, predict_proba is available
   model = RandomForestModel(task="classification")

Classification
--------------

SIMCA (soft independent modeling of class analogy)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

SIMCA builds one PCA model per class. A sample is accepted by a class when
its Q residual (squared distance to the class PCA subspace) is below the
Jackson-Mudholkar limit at significance level ``alpha``, computed from the
eigenvalues of the discarded components. Among the accepting classes the one
with the smallest Q residual wins; a sample accepted by no class is reported
as not assigned. ``model.q_residuals(X)`` returns the Q residuals of every
sample for every class.

The Q residuals are compared as they are, in the scaled units of each class
(``scale=True``) and not relative to its limit. For a sample that several
overlapping classes accept, the smallest Q residual is therefore not always the
best relative fit: compare ``model.q_residuals(X)`` with ``model.boundaries_``.
The numbers of engiNIR's PLS models were compared with those of Sartorius
SIMCA 18; these class models were not.

.. code-block:: python

   from enginir.models import SIMCA

   model = SIMCA(n_components=5, alpha=0.05)
   model.fit(X_train, y_train)          # y_train: string or integer labels
   y_pred = model.predict(X_test)       # "unknown" or -1 = not assigned to any class

Samples accepted by no class get ``-1`` for integer labels,
``"unknown"`` for string labels (including object arrays such as a pandas
Series), ``nan`` for float labels and ``None`` otherwise. For unsigned labels,
predictions use ``int64`` unless a label exceeds its range, in which case
an object array preserves both the labels and ``-1``. Requested
``n_components`` are reduced, with a warning, for classes whose data have too
few independent samples to leave a residual subspace.

``model.score(X_test, y_test)`` reports accuracy. A sample from a fitted
class counts as an error if the model rejects it. Pass ``sample_weight`` to
weight the samples when computing the score.

LDA classifier
~~~~~~~~~~~~~~

Linear Discriminant Analysis with optional PCA pre-reduction to handle
high-dimensional spectral data.

.. code-block:: python

   from enginir.models import LDAClassifier

   model = LDAClassifier(n_pca_components=20)
   model.fit(X_train, y_train)
   y_pred = model.predict(X_test)

Choosing a model
----------------

In a project you choose among PLS, PCR, O-PLS, PLS-DA and PCA (`Models in a project`_). The
other estimators work on arrays, in function mode.

.. list-table::
   :header-rows: 1
   :widths: 20 20 60

   * - Model
     - Type
     - When to use
   * - PLSRegression
     - Regression
     - Primary choice for NIR quantification; interpretable; handles collinear spectra.
       As PLS-DA in a project also for classes
   * - OPLSRegression
     - Regression
     - As PLS, when you want to read the loadings: one component for the target, the rest apart
   * - PCR
     - Regression
     - Useful when Y is noisy; interpretable via PCA loadings
   * - SVRModel
     - Regression
     - Non-linear relationships; small-medium datasets
   * - RandomForestModel
     - Regression
     - Non-linear; robust to outliers; feature importance available
   * - MLPModel
     - Regression
     - Large datasets with complex non-linearities
   * - SIMCA
     - Classification
     - Class modeling; detection of samples outside all classes
   * - LDAClassifier
     - Classification
     - Multi-class discrimination; linear decision boundaries

Fitting speed
-------------

A fit in a project (:meth:`enginir.Project.fit`, or **Fit Model** in the viewer)
with a recipe without MSC or EMSC works on sums: one pass over the pixels
builds XᵀX per fold group, and every fold, every component count of the
component curve and the final model are fitted from those sums. Held-out
ROIs are predicted from their mean spectra. One more pass computes what is
per pixel (T², DModX, every pixel's held-out prediction). The band proposal
works on the same sums. The results equal the classical fit within
floating-point precision.

On a calibration set of 20 ROIs and 396 000 pixels × 176 bands (SNV, 7
folds, component curve to 15), a fit took 43 s and 1.7 GB of memory with
NIPALS and takes 4.5 s and 0.45 GB with the kernel engine. With MSC or EMSC
the recipe is fitted inside every fold, so the folds keep their own pass
over the pixels; they still use the kernel engine.

Models that engiNIR 1 fitted with NIPALS or the full SVD keep their record and predict as before.
engiNIR 2 no longer has these algorithms; a refit uses the kernel engine, says so in the log and
compares the metrics.
On machines that share their cores with other work, the engine's passes
use half the logical CPUs; set ``ENGINIR_BLAS_THREADS`` to change that.

Models in a project
-------------------

In a project (:class:`enginir.Project`), every pixel spectrum of an ROI is a data point of the fit with the ROI's
target value; cross-validation keeps the pixels
of one ROI together, and the reported metrics are per ROI, from the mean of
its held-out pixel predictions.

Project models are ``PLS``, ``PCR`` and ``O-PLS`` for a target with numbers, ``PLS-DA`` for one
with classes, and ``PCA`` without a target. :meth:`enginir.Project.fit` uses
every calibration ROI with a value for the target:

.. code-block:: python

   from enginir import PreprocessingRecipe, Project

   project = Project.open("project.h5")
   model = project.fit("moisture", recipe=PreprocessingRecipe(snv=True),
                       model="PCR", n_components=5)
   print(model.metrics["rmsecv"])

**PCA** describes the calibration spectra, with or without target values. Use it to find groups,
drifts and unusual ROIs before you calibrate, and to see where a scan differs from what you
know (T² and DModX maps). It has no error of prediction, so it gets no verdict:

.. code-block:: python

   pca = project.fit(recipe=PreprocessingRecipe(snv=True))   # no target; components: auto
   pca.predict("tray.eiff").map                              # the scores of every pixel

**PLS-DA** tells classes apart, such as suppliers or coating batches. Define a target with
classes, give the ROIs their class and fit:

.. code-block:: python

   project.add_target("Supplier", classes=["A", "B", "C"])
   project.set_value("tablet 1", "Supplier", "B")
   ...
   model = project.fit("Supplier", recipe=PreprocessingRecipe(snv=True), n_components="auto")
   report = model.class_report()      # table, sensitivity and specificity, cross-validated per ROI
   model.predict("tray.eiff").class_map()        # per pixel; -1 outside the model
   [(row.assigned_class, row.class_shares) for row in model.predict_rois().rois]

An ROI gets the class with the largest mean value. When most of its pixels lie outside the
model, it gets none: the model has not seen such spectra. This is no identity test, however.
A foreign material whose spectrum lies within the limits still gets the class it resembles most.

The project stores the calibration set, the cross-validation scheme, the metrics
and the fitted model. Calibration converts each ROI's raw spectra with its own
reference correction before the recipe is applied (raw counts stay ``uint16`` until
then). A model therefore fixes three pieces of input provenance:

- the calibration set
- the input contract
- the preprocessing recipe

Prediction must satisfy that frozen contract before the estimator is used.
When the recipe enables MSC or EMSC, the fitted calibration-side transformer state
is stored with the prediction-model artifact and restored after project reopen.
