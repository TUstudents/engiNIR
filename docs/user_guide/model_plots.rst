Reading the Model plots
=======================

Every plot of the viewer's Model workspace has a **?** button in its header that
shows how to read it. The same texts are collected here, page by page.

Two levels appear throughout. **Per ROI** numbers are computed over ROI means: the
target, the cross-validation folds and the reported model quality are per ROI.
**Per pixel** numbers are computed over single spectra, the pixels the model
is fitted on: R²X, R²Y over pixels, DModX and T² with their limits. Single pixels
are noisy, so pixel numbers are worse than ROI numbers; a plot names its level in
its title or legend.

Fit page
--------

**Predicted vs target value, per ROI**

Each point is one ROI: its target value against the mean of its pixels'
cross-validated predictions, so the statistics are per ROI. Q² (the
cross-validated R²), RMSECV (per ROI) and bias come from these points; RMSEE
(per ROI) and R²adj from the fit. Points should lie along the dashed line. A
tilt (low values over-, high values under-predicted) means the model is pulled
to the mean; points in groups by dataset mean the model may separate scans
rather than the target.

**Residuals, per ROI**

Per ROI: the cross-validated prediction minus the target value, against the
target value. Residuals should scatter around zero with no pattern. A slope
means the model is pulled to the mean; a curve means a non-linear relation; one
level far off points to a problem with those samples or their target values.

**Target value distribution, per ROI**

Per ROI: how many ROIs have each target value (one bar per value when there are
at most 12 distinct values, else bins). A model predicts best inside the range
it was calibrated on and where values are dense; few distinct levels limit how
many components the data can support.

**Calibration scores (components 1 and 2), per ROI**

Each point is one ROI: the mean of its pixels' scores on the first two
components (LV for PLS, PC for PCR and PCA), colored by target value or class.
The gray ellipses are Hotelling's T² limits for single calibration pixels; ROI
means sit well inside them. The colored ellipses are computed from the ROI
means: an ROI outside them is unusual among the ROIs. A smooth color gradient
means the first two components follow the target.

Spectral page
-------------

**Regression coefficients**

The regression coefficients over the model's bands: how much each band adds to
the prediction, in the units of the preprocessed spectra. Broad features at
known absorption bands are a good sign; many sharp swings from band to band, or
large values at the detector ends, suggest the model fits noise.

**Scaled coefficients (CoeffCS)**

The coefficients in the model's scaled units (SIMCA's CoeffCS): each
coefficient times its band's scaling, divided by the target's. Comparable
between bands, so their size shows importance when bands are scaled
differently.

**Loadings (components 1 to 3)**

The loadings of the first three components over the bands: which spectral
shape each component describes. A loading that looks like an absorption band is
chemistry; a smooth slope or offset is usually scatter or baseline; a rough,
noisy loading is a component that models noise.

**VIP**

VIP (PLS): the weight of each band in the components, weighted by how much of
the target each component explains; the mean of VIP² is 1. Bands above 1 matter
more than average, below 0.8 little. The model's mean spectrum is shaded
behind. High VIP at the detector ends or in a saturated band is a warning, not
chemistry.

**VIP, sorted**

VIP of every band, sorted from the largest, with the five largest listed. Bars
above 1 (colored) are the bands the model relies on most; the share of bands
above 1 is in the VIP plot.

**Selectivity ratio**

Selectivity ratio (PLS and PCR): per band, the variance explained by the
model's prediction direction divided by the variance it leaves. Independent of
how one algorithm spreads weights over components. Values well below 1
everywhere mean most spectral variation is unrelated to the target.

Components page
---------------

**RMSECV (per ROI) and RMSEE (per ROI) vs components**

Per ROI, against the number of components: RMSECV (per ROI) with its standard
error (cross-validated) and RMSEE (per ROI) (fit, with R − A − 1 degrees of
freedom). The vertical line is the model's number; the list gives each rule's
choice and the number that decided it, and what the noise guard changed. RMSECV
(per ROI) that keeps creeping down after a clear knee usually means optimistic
folds, not more chemistry.

**R²Y and Q² vs components, per ROI**

Per ROI: R²Y(cum), the share of the target the fit explains, and Q²(cum), the
share it predicts in cross-validation, both over ROI means. The shaded gap is
what the fit gains over prediction; a gap that widens with more components is
over-fitting.

**Each component: Q²ₐ, ΔR²X, roughness**

Each component on its own: Q²ₐ (per ROI, how much it improves the prediction;
the dashed line is the limit L of SIMCA's rule R1), ΔR²X (per pixel, the share
of the spectra it explains) and the Durbin–Watson value of its weights (violet,
right axis: 0 smooth, 2 noise). Gray components explain under 1 % of the
spectra and do not improve the prediction: noise, which the noise guard drops.

**R²X and R²Y vs components, per pixel**

Per pixel, against the number of components: R²X(cum), the share of the spectra
explained, and R²Y(cum), the share of the target explained over single pixels.
Single pixels are noisy, so R²Y per pixel stays below the ROI value; R²X
levelling off shows where the spectra have no more structure.

Distance page
-------------

**Distance to the model (DModX), per pixel**

Per pixel: the distance of each calibration pixel to the model (normalized
DModX), with its 0.95 limit. About 5 % of the pixels should lie above it; many
more mean the pixels are not one homogeneous population. Bins go up to the
99.5th percentile; the gray bar holds the rest.

**Hotelling's T², per pixel**

Per pixel: Hotelling's T² of each calibration pixel in the model's components,
with its 0.95 limit. About 5 % should lie above it; a long tail means extreme
pixels such as glints or edges. Bins go up to the 99.5th percentile; the gray
bar holds the rest.

**Pixels above the limits, per ROI**

Per ROI: the share of its calibration pixels above the DModX limit (bars,
colored by target value or class) and above the T² limit (markers), sorted from the
largest. The dashed line is the 5 % a 0.95 limit expects. ROIs far above it
have spectra the model does not describe: another substrate, saturation, drift
along a scan. Click a bar to select the ROI.

Evidence page
-------------

Is the model more than chance? Press **Test**: the model is fitted again with exchanged
target values, and without each fold. All three tests count samples, never pixels: many
pixels of few samples prove little. From Python: :meth:`enginir._workflow.Model.permutation_test`,
:meth:`~enginir._workflow.Model.cv_anova` and :meth:`~enginir._workflow.Model.jack_knife`.

**Permutation test**

The target values are exchanged between the samples and the model is fitted and
cross-validated again, many times. Each pair of dots is one such model: further
left, its values resemble the real ones less. The diamonds are the real model.
Its Q² must lie clearly above all blue dots; p is the share of exchanged models
that reach it. The dashed Q² line should meet the left axis below 0.05.

**CV-ANOVA**

Whether the cross-validated error is smaller than the spread of the target
values by more than chance. Samples are counted, not pixels, and each component
uses two degrees of freedom, as in SIMCA. A p below 0.05 is usually called
significant; with few samples for the components there is no p.

**Scaled coefficients (CoeffCS), 95 % interval**

The scaled coefficients with their 95 % interval, from the models of the folds
(jack-knife). Where the interval contains zero, the band has no proven
influence on the prediction.

**VIP, 95 % interval**

VIP with its 95 % interval from the models of the folds. A band is safely
important where the whole interval lies above 1.

Contributions page
------------------

Why is this ROI different? Choose the ROI above the plots, or select it in any plot, the
image or the ROI table, and what it is compared with. The spectra are read when the page
is opened. In Predict, a click on a map pixel and **Why?** show the same plots for that
pixel. From Python: :meth:`enginir._workflow.Model.contributions`.

The figures follow SIMCA 18. Its help does not say how the weights of all components are
combined for T²; engiNIR takes the combination that makes the difference in T², so these
bars may differ from SIMCA's.

**Contributions to the score**

The chosen ROI's mean spectrum minus the calibration average (or another ROI),
band by band in the model's scaled units, times how much the band counts for
the score of the component (the size of its weight, for PCR of its loading),
as SIMCA's contribution plot. Tall bars are the bands that make the ROI
different; a bar's sign says whether its spectrum lies above or below there,
not whether the score rises or falls.

**Contributions to T²**

As the contributions to the score, for all components together: each counts as
much as it adds to the difference in T². An ROI with a high T² is an extreme
of what the model knows; the bars show in which bands.

**Contributions to DModX**

What the model does not describe of the ROI's mean spectrum: the residual of
each band times the square root of the share of the band the model explains
(R²VX). Tall bars are bands that behave unlike the calibration, e.g. a
substance or a defect it never saw. The residual is that of the ROI itself,
whatever it is compared with.

**Contributions to the predicted value**

The difference of each band times its scaled coefficient, divided by the
length of all coefficients. Here the sign counts: bars above zero raise the
predicted value, bars below lower it, and together they give its whole
difference.

Compare page
------------

Two to five models of one target side by side: select them in the **Models** panel (Ctrl
or Shift and click) and press **Compare**. A line above the plots says when the models
have different ROIs, target values or folds. engiNIR ranks nothing. From Python:
:meth:`enginir.Project.compare_models`.

**RMSECV (per ROI) vs components**

The cross-validated error of each model with 1, 2, ... components, per ROI;
the circle marks the number the model uses. Curves of models with different
ROIs or folds cannot be compared directly: the line above the plots says so.

**Scaled coefficients (CoeffCS)**

The coefficients of each model in its own scaled units (CoeffCS). Models with
different preprocessing or signal have different scales: compare where the
peaks lie, not how high they are.

**Predicted vs target value, per ROI**

Per ROI: the target value against the cross-validated prediction of each
model. Points of all models should lie along the dashed line.

**Error per ROI**

Per ROI, ordered by target value: the cross-validated prediction minus the
target value of each model. An ROI that is wrong in every model points to its
target value or the sample; one that is wrong in a single model points to that
model.

PCA models
----------

A PCA has no target. These plots replace the ones that need one; coefficients, VIP and
selectivity ratio do not exist for it.

**R²X of the components, per pixel**

Per pixel: the share of the spectra each component of the PCA explains. Use the
components before the bars become small and even; later ones mostly describe
noise.

**Scores (components 1 and 3), per ROI**

Each point is one ROI: the mean of its pixels' scores on the first and the
third component, next to the plot of the first two. A group or a single ROI
apart here but not there differs only in the third component.

**Hotelling's T² and DModX, per ROI**

Each point is one ROI: the share of its pixels above the T² limit against the
share above the DModX limit (0.95 each, so about 5 % is expected). Far right:
an extreme of what the PCA describes. Far up: spectra the PCA does not
describe. Click a point to select the ROI.

**R²X vs components, per pixel**

Per pixel, against the number of components: R²X(cum), the share of the spectra
explained. The vertical line is the model's number. A PCA has no target, so
nothing is cross-validated: choose the number at the knee of the curve.

PLS-DA models
-------------

A PLS-DA model gives a class instead of a number. These plots replace the ones of
numbers.

**Classes in cross-validation, per ROI**

Per ROI, cross-validated: how many ROIs of each class (rows) were given which
class (columns). The diagonal is right; a number beside it names the two
classes the model confuses.

**Sensitivity and specificity, per ROI**

Per ROI, cross-validated, for each class: the sensitivity is the share of its
ROIs that were given it, the specificity the share of the other ROIs that were
not. A low sensitivity means the class is missed, a low specificity that others
are taken for it.

**ROIs per class**

How many calibration ROIs each class has. A class with far fewer ROIs than the
others is learned badly, and its sensitivity changes in large steps.

**ROIs with a wrong class vs components**

Per ROI, against the number of components: how many ROIs were given a wrong
class in cross-validation. The vertical line is the model's number. Use the
smallest number that reaches the low end of the curve.

**Q² over all classes vs components, per ROI**

Per ROI, against the number of components: Q²(cum) over all classes, how well
the class membership (1 or 0) is predicted in cross-validation. It can still
rise when the number of wrong ROIs no longer falls: the classes move further
apart.

**Scaled coefficients (CoeffCS) per class**

The scaled coefficients of each class: bands above zero speak for the class,
bands below against it. Compare the curves to see which absorption separates
the classes.
