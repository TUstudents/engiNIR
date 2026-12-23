Coming from SIMCA
=================

If you know SIMCA, most of engiNIR will look familiar. This page says what has another name, what
is computed differently and what is missing. "SIMCA" means the program here; the
class-modeling method of the same name is a different thing (:doc:`models`).

The same thing by another name
------------------------------

.. list-table::
   :header-rows: 1
   :widths: 30 30 40

   * - SIMCA
     - engiNIR
     - Remarks
   * - Observation
     - Pixel, and ROI
     - A row of a SIMCA table is one spectrum. In engiNIR a sample is an ROI with many pixels.
       Pixels are fitted, ROIs are tested and reported.
   * - X and Y variables
     - Bands and target
     - One target per model.
   * - Workset
     - Calibration set
     - Built by the fit from all calibration ROIs with a value.
   * - Prediction set
     - Prediction ROIs
     - With a target value they give the RMSEP.
   * - Excluded observation
     - Excluded ROI
     - The viewer asks for the reason.
   * - Observation ID
     - Sample label
     - ROIs with one label are one sample.
   * - Spectral filters
     - Preprocessing recipe
     - Fitted filters (MSC, EMSC) are fitted again inside every fold.
   * - PCA-X
     - PCA
     -
   * - OPLS
     - O-PLS
     - Named "1 + 3 LV": one predictive and three orthogonal components.
   * - Autofit
     - Components: Auto
     - With a choice of rules; one-SE by default.
   * - DModX, Hotelling's T²Range
     - DModX, Hotelling's T²
     - The same formulas, the same 0.95 limits.
   * - Observed vs. Predicted, CoeffCS, VIP
     - The same plots
     - Fit and Spectral pages.
   * - Contribution plot
     - Contributions page, **Why?** on a map
     -
   * - Permutations, CV-ANOVA
     - Evidence page
     -
   * - Report generator
     - Model > Model Report...
     - A fixed report, not a template.

What gives the same numbers
---------------------------

The PLS model, its limits and the shared preprocessing agree with SIMCA 18.1 to float32
precision; :doc:`fit_specification` lists what was compared, on which data. The formulas of
O-PLS, its VIP, PLS-DA and the contributions follow SIMCA's help. They are tested against the
published algorithms and scikit-learn, but have not yet been compared with SIMCA's own numbers.

What differs, and why
---------------------

- **Cross-validation.** engiNIR fits the complete model again without each fold; SIMCA removes
  one component at a time. engiNIR's Q² is stricter, usually somewhat lower. CV-ANOVA, the
  jack-knife intervals and the permutation test use these folds and differ with them.
- **What is counted.** Folds, metrics, CV-ANOVA and permutations count samples, not spectra. In a
  SIMCA project with thousands of pixels as observations, nearly every model is significant.
- **PCA has no Q².** SIMCA estimates one; for pixels of an image, neighbors predict each other
  and such a number says little. engiNIR shows R²X.
- **Contributions to T².** SIMCA's help does not say how it combines the weights of several
  components, so these bars may differ.
- **DModX of a prediction ROI** is judged by its pixels: an ROI is outside the model when more of its
  pixels lie above the limit than in 90 % of the calibration ROIs.

What engiNIR adds
-----------------

Scans instead of tables: dark and white references, ROIs on the image, maps of predictions,
classes, distances and intervals; the raw counts of every ROI in the project; checks that say what
a model still lacks; a verdict; an audit trail that every project has.

What it does not have
---------------------

Several Y variables in one model, hierarchical and batch models, O2PLS, class modeling in
projects, user-defined plots, and accounts with electronic signatures.
