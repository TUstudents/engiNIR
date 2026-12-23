Fit specification
=================

A model fitted in a project records exactly how it was fitted: how the
validation folds were formed, which pixels were used, how X and Y were
scaled and which pixels were left out. ``model.refit()`` repeats it, and the
numbers can be compared with Sartorius SIMCA 18.

Everything is set with ``fit_spec`` (a mapping, or the typed
:class:`~enginir.project.FitSpec`); keys left out keep their defaults. The
scaling is a model setting and is passed like ``n_components``:

.. code-block:: python

   model = project.fit(
       "API content", recipe=PreprocessingRecipe(snv=True), n_components=2,
       x_scaling="center", y_scaling="uv",
       fit_spec={
           "folds": {"rule": "round_robin", "n_folds": 7, "group_by": "sample"},
           "pixels": {"per_roi": 40, "seed": 1},
           "exclusion": {"method": "dmodx", "level": 0.95},
       })
   model.record.fit_specification      # the complete FitSpec, as stored

The viewer's Fit settings sets the same options (**Hold out together** and
the **Fitting** group), and the Project browser's inspector shows them for a
stored model.

Validation folds
----------------

Pixels are the data points of the fit, but targets and metrics belong to ROIs: the pixels
of one ROI are never split between calibration and validation, and the
reported metrics are per ROI (held-out pixel predictions averaged per ROI).

By default the ROIs are dealt **round-robin** to 7 folds: the ROI at position
*i* of the calibration set goes to fold *i* mod 7, and with fewer than 7 ROIs
every fold holds out one ROI. ``cv=5`` gives five folds, ``cv="logo"``
leaves one ROI out at a time (``"rule": "leave_one_group_out"`` in
``fit_spec``).

**Several ROIs from one sample.** When ROIs come from the same physical
sample, for example three regions of one tablet, holding out one while the
others stay in calibration leaks that sample into its own validation and
RMSECV (per ROI) comes out too low. Give their ROIs the same sample label (the
**Sample** column of the ROI table, or ``project.set_sample``) and hold them
out together:

.. code-block:: python

   for roi in ("T1 a", "T1 b", "T1 c"):
       project.set_sample(roi, "tablet 1")
   model = project.fit("API content", n_components=2,
                       fit_spec={"folds": {"rule": "leave_one_group_out",
                                           "group_by": "sample"}})

``"group_by": "target"`` holds out the ROIs with the same target value
together, without labels; with round-robin the levels, sorted by value, are
dealt like venetian blinds, so every fold spans the range. The groups a fit
used are stored with it: a refit repeats them even after labels are edited,
and warns when the current labels would group differently.

Choosing the number of components
---------------------------------

Every PLS and PCR model stores its **component curve**: for 1, 2, … up to
10 components (fewer with few samples, more when the fit asks for more; 15
before engiNIR 1.7.3), the cross-validated RMSECV (per ROI) with its
standard error, Q²(cum), R²Y(cum) and R²X(cum), computed with the model's own
folds. R²Y always rises with more components; RMSECV (per ROI) and Q² improve, level off
and then get worse once components fit noise. The gap between R² and Q² shows
where that starts.

``n_components="auto"`` chooses the number by a rule and stores it, so a refit
repeats it:

.. code-block:: python

   model = project.fit("API content", recipe=PreprocessingRecipe(snv=True),
                       n_components="auto")              # rule: one SE
   model.record.hyperparameters["n_components"]               # the chosen number
   curve = model.component_curve                           # the arrays, and every
   curve["suggested_one_se"], curve["suggested_min_rmsecv"], curve["suggested_q2_limit"]

The rules (``fit_spec={"components": {"rule": ..., "max": ...}}``):

- ``one_se`` (default): the smallest number whose RMSECV (per ROI) is within one standard
  error of the lowest. It picks the simplest model that is not clearly worse
  than the best, and stops before a long flat tail of the curve.
- ``min_rmsecv``: the lowest RMSECV (per ROI). It tends to take too many components,
  because the curve is noisy near its minimum.
- ``q2_limit``: add components while each one's Q² exceeds 0.05 (0 with more
  than 100 samples), SIMCA's Autofit rule R1; it stops earliest, often at a
  scatter component that predicts nothing on its own.
- ``f_test`` (Haaland and Thomas, 1988): the smallest number whose PRESS is not
  significantly larger than the lowest, by an F test over the independent
  samples (fold groups) at α = 0.25. A standard in NIR calibration software;
  it does not need the standard error, which is unstable with few samples.
- ``q2_lookahead``: as ``q2_limit``, but a component that fails is kept when the
  next one passes, so a scatter component does not stop the fit.

**The noise guard** (``"noise_guard": "on"``, the default with ``"auto"``) runs
after the rule. It caps the number at one more than the components that each
explain at least 0.5 % of the spectra (ΔR²X), then drops trailing components
that explain under 1 % of the spectra *and* do not improve the prediction
(Q²ₐ ≤ 0.05): components that model noise (SIMCA's rule N4 with R1). The rule's
own number is stored as ``components/rule_choice``; ``"noise_guard": "off"``
chooses as engiNIR 1.3 did.

.. code-block:: python

   model = project.fit("API content", n_components="auto",
                       fit_spec={"components": {"rule": "f_test"}})
   spec = model.record.fit_specification
   spec.components_rule_choice, spec.components_selected  # before and after the guard
   curve["noise"], curve["structure_ceiling"], curve["dw_weights"]

A worked example, a real model of 20 ROIs from 4 scans (levels 1, 4, 7, 10),
fitted before engiNIR 1.7.3 with a curve to 15 components:
RMSECV (per ROI) fell steeply to 4 components and then crept down to 15. ``one_se``
chose 7, ``min_rmsecv`` 15, ``q2_limit`` 1 (component 2, a scatter component,
had Q² = −0.02), ``f_test`` and ``q2_lookahead`` 6. Components 6 and later each
explained under 0.5 % of the spectra, and the Durbin–Watson value of the
weights (0 smooth, 2 noise) rose fourfold at component 6: the guard turned 7
into 6.

The curve also stores, per component, the RMSEE (per ROI) over ROI means (it rises once
the components use up the degrees of freedom), the noise flag and the
Durbin–Watson value of each component's weights, a measure of how noise-like it
is (a diagnostic, not a rule).

**Fold warnings.** A fit records, and the viewer shows, conditions that make
the cross-validation optimistic (``model.record.cv_spec["warnings"]``):

- ``few_groups``: fewer than 7 independent samples;
- ``one_level_per_file``: the ROIs of a dataset share one target value but
  are held out in different folds. Held-out ROIs then have ROIs of their own
  scan in calibration, and the model can learn the scan instead of the target.
  Give each such scan's ROIs one **Sample** label so they are held out
  together.
- ``sample_split``: ROIs with one sample label, e.g. three measurements of one
  tablet, are held out in different folds. The model is then tested with samples
  it has seen. Hold them out together:
  ``fit_spec={"folds": {"group_by": "sample"}}``, or **Hold out** in the Fit
  settings. The check of a model follows the labels of today, also for
  models fitted before.

No rule repairs an optimistic curve: with such folds RMSECV (per ROI) keeps falling as
components fit what makes each scan different.

A few things to keep in mind:

- The number follows the independent sources of variation in the spectra,
  not the target: a three-component blend has two free concentrations, and
  scatter (particle size, surface roughness) adds more. The first components
  of raw spectra are often concentration and scatter; the loadings on the
  **Spectral** page show which is which.
- Preprocessing changes the number: SNV or a derivative removes scatter
  before the model sees it. Compare preprocessings each at its own suggested
  number, not at a fixed one.
- With pixels, the independent samples are the ROIs (or samples), not the
  pixels. Keep the number well below the number of samples, and keep the
  folds grouped: otherwise extra components learn each ROI's peculiarities and
  RMSECV (per ROI) keeps falling.
- R² above 0.95 is a statement about the fit, not about prediction; an RMSECV (per ROI)
  far below the reference method's own error means overfitting.

engiNIR refits every fold with all components, so its Q² is stricter than
SIMCA's (see the comparison below). Every model also stores RMSEE and the
adjusted R² (per pixel as SIMCA computes them, and per ROI), the scaled
coefficients (CoeffCS), and the Hotelling T² and distance to the model of
every calibration pixel with their limits at 0.95 (SIMCA's default level)
and at 0.99.

Pixel subsample
---------------

Larger ROIs contribute more pixels and so weigh more. ``"pixels":
{"per_roi": n, "seed": s}`` draws *n* pixels from every ROI (at most the
smallest ROI's pixel count), so every ROI weighs the same. The draw depends
only on the seed and each ROI's stored spectra, not on ids, ROI order or the
software version; adding an ROI does not change the others' pixels. Every
fold, the final model and the reported metrics use the drawn pixels; a refit
draws again and reports a different sample.

Fitting reads the stored spectra in batches. It reads every pixel to
compute each ROI's SHA-256 digest, then converts only the selected pixels
with the white and dark references of their sensor rows. A smaller sample reduces the size of
the calibration matrix. The largest ROI must still fit in memory. Choose
enough pixels to leave at least two in the calibration part of every fold.

Scaling
-------

New models center the spectra and scale the target values to unit
variance (``x_scaling="center"``, ``y_scaling="uv"``), as usual for spectra
and in SIMCA. ``"uv"`` divides by the standard deviation (N − 1),
``"pareto"`` by its square root. Centering and scaling are learnt inside
every fold. For one target, the Y scaling does not change the predictions.
``PLSRegression`` and ``PCR`` take the same defaults when used on arrays
(X centered, Y unit variance).

Excluding pixels above DCrit
----------------------------

DModX is the distance of a spectrum to the model: the size of the part the
model cannot describe, relative to the typical residual of the calibration
spectra (1 is typical). It finds spectra the calibration set has never seen,
such as glare, shadows, background at a tablet's edge or a foreign material;
a pixel that is only more concentrated lies along the model and is not above
DCrit. DCrit is the limit at a chosen level: at SIMCA's default 0.95, about
5 % of normal spectra lie above it (at 0.99, about 1 %).

``"exclusion": {"method": "dmodx"}`` fits the model, leaves out the pixels
above DCrit (largest distance first) and refits, in one or two
``rounds``. No ROI loses more than ``max_fraction`` (20 %) of its pixels,
and ROIs are never left out: an ROI with more outlying pixels than its share
is flagged. The exclusion runs inside every validation fold on that fold's
calibration pixels only, so the held-out ROI is predicted from all its pixels,
as a new scan is, and RMSECV (per ROI) is not flattered. ``model.excluded_pixels``
lists the excluded pixels per ROI.

``"formula": "dmodx-1"`` (default) treats all bands alike; ``"dmodx-2"``
weights each band's residual by its modeling power, SIMCA's default.
Weighting turns down the bands the model does not describe, which is where a
contaminant or glare often shows, so the unweighted form is the default for
excluding pixels. :func:`~enginir.validation.dmodx`,
:func:`~enginir.validation.dmodx_limit` and
:func:`~enginir.validation.modelling_power` compute both forms directly.

Choose the number of components first: real chemical variation the model
leaves out ends up in the residuals and would make valid pixels look
outlying.

Comparison with SIMCA 18
------------------------

A reference project (``tests/data/simca_reference``) was fitted in engiNIR
and in SIMCA 18.1. engiNIR converts raw counts to absorbance (SIMCA has no
such conversion); from the absorbance tables on, these agree to float32
precision:

- the PLS model: scores, weights, loadings, coefficients, fitted values,
  VIP, R²X, R²Y, RMSEE (per ROI) (N − 1 − A), and predictions of a test set (RMSEP (per ROI))
- SNV and the Savitzky-Golay first derivative (SIMCA drops the 7 edge
  bands of a 15-point window; so do engiNIR's recipes, while the transformer
  alone extrapolates them by default)
- Hotelling's T²Range and T²Crit, DModX (unweighted and weighted), DModXPS,
  DCrit and the modeling power

Differences:

.. list-table::
   :header-rows: 1
   :widths: 30 35 35

   * - Topic
     - SIMCA 18
     - engiNIR
   * - Cross-validation
     - one component at a time on the full model's residuals; the held-out
       rows were part of the model that deflated them, so Q² is more
       optimistic
     - every fold refits the complete model on its calibration ROIs
   * - CV groups by a variable (e.g. concentration)
     - sorts the observations and cuts them into equal blocks, which can
       split a sample across folds
     - not offered; ``group_by="target"`` or ``"sample"`` never splits a
       sample
   * - CV groups by an ID
     - one group per value
     - ``leave_one_group_out`` with ``group_by="roi"`` or ``"sample"``
   * - Default CV groups
     - every Nth observation
     - round-robin over ROIs: the same partition on ROI means
   * - Scaling ``none``
     - offered
     - not offered: every scaling centers
   * - AsLS baseline correction
     - offered (Eilers' algorithm; the reference exports match it with
       λ 10000, p 0.001, 10 iterations)
     - offered in recipes (``asls=True``, the same algorithm); chosen in
       scripts, not in the viewer
