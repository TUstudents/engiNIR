# Model workspace diagnostics contract v3

## Status

- Version: `v3`
- Status: active contract for engiNIR 2.0; the file format `enginir-2.0` is the
  only format engiNIR reads and writes (project-schema contract, Compatibility policy)
- Scope: `Model` workspace visual hierarchy, required diagnostics, PLS/PCR plot contract, persistence expectations for reopening saved models

## Goal

Define the concrete diagnostics contract for the viewer `Model` workspace so
that fitting is not just a form submission followed by a status line.

The `Model` workspace must answer these questions immediately:

- what target is being modeled
- whether the current calibration set is valid and ready to fit
- whether the fitted model is good enough
- where the model fails
- what the latent variables are doing
- which wavelengths drive the model

This contract exists to prevent the `Model` workspace from regressing into:

- controls without diagnostics
- text-only summaries with no scientific plots
- diagnostics that require refitting because they were not persisted
- PLS-specific views that do not generalize to PCR

## Dependencies

This contract depends on:

- `viewer-workspace-ui-contract_v3.md`
- `calibration-set-model-contract_v3.md`
- `dataset-reference-correction-contract_v3.md`

If this contract conflicts with a looser UI convenience, scientific
interpretability wins.

## Core decisions

- the `Model` workspace is a diagnostics workspace, not only a fit-control form
- one model has one primary diagnostics view and multiple secondary diagnostics
- `Predicted vs target value` is the required primary plot after fit
- diagnostics must render for reopened saved `ModelRecord`s without refitting
- the diagnostics shell is model-agnostic first, with the detail plots of each model type
  layered underneath
- ROI-grouped validation semantics from `calibration-set-model-contract_v3.md` remain authoritative

## Layout contract

The `Model` workspace uses the window frame of
`viewer-workspace-ui-contract_v3.md` (engiNIR 1.6) and has three functional
regions:

1. the Fit settings, in the Settings dock at the right of the window
2. the center primary diagnostics area: the pages of plot panels
3. the summary column beside the pages: fit summary and metrics

Targets and target values are not part of the workspace: targets are
selected from Project > **Targets...** (or the Model page's **Target...**)
and the Target row of the Fit settings, and defined with **New Target...**
(a name and a unit; in the Project menu, the Target dialog and the ROI
table; **Target...** opens it directly while the project has no target), values are edited in the ROI table (the Values step of the
workflow strip, or the ROI table tab of the bottom panel).

Required meanings:

### Fit settings

Must contain:

- the target, chosen in the Target row
- the fit itself: target, signal unit, preprocessing, bands, model,
  components, validation and the Fitting group in foldable parts, with
  **Fit Model** at the foot (`viewer-workspace-ui-contract_v3.md`, Model
  workspace). A fit builds or reuses the calibration set (all calibration ROIs
  with a value for the target, from all datasets), so there is no separate
  calibration-set build step. The preprocessing follows the Explore preview,
  but is shown and chosen in the Fit settings, never taken silently.
- fit preflight / readiness state, including the number of labeled ROIs per
  dataset and the ROIs left out (for example by a different wavelength
  axis); what the project still needs is in the Checks tab
  (`headless-workflow-contract_v3.md`, Guidance)
- **Load Model Settings**, which fills the Fit settings with the selected
  model's choices

### Center primary diagnostics area

Must be dominated by model-quality feedback, not by the Explore plots.

Required v3 primary plots:

- `Predicted vs target value`
- `Residuals`

Default emphasis after a successful fit:

- `Predicted vs target value`

The center area is a set of named pages of plot panels. It follows the Plot
Panel Policy in `viewer-workspace-ui-contract_v3.md`: every diagnostic can be
maximized and exported as PNG, SVG and CSV.

Required v3 pages, in this order:

1. `Fit`
   - `Predicted vs target value` in the first slot
   - `Residuals`
   - target distribution
   - latent scores, with the Hotelling T² ellipses at 0.95 and 0.99 of the
     first two components: of the calibration pixels
     (the pixels the model is fitted on), and of the ROIs (computed from their
     mean scores: centered on their mean, shaped by their
     covariance, limit `2(n−1)/(n−2)·F(level; 2, n−2)` for `n` ROIs, at
     least 4), with a legend naming both
2. `Spectral`
   - regression coefficients
   - scaled coefficients (CoeffCS)
   - loadings of the first (up to) three components
   - VIP (PLS): VIP over
     wavelength with lines at 1.0 and 0.8 and the model's mean spectrum
     shaded behind it, and VIP sorted from the largest value (bands as bars)
   - selectivity ratio (PLS and PCR) over wavelength with
     the mean spectrum behind it
   Plots over wavelength leave a gap where a band selection leaves out
   bands
3. `Components` (`calibration-set-model-contract_v3.md` §7.4),
   2 × 2, every plot naming its level:
   - **RMSECV (per ROI)** with its standard error, RMSEE (per ROI) as a
     second line, the model's number marked, and every rule's
     suggestion listed with its reason (e.g. "Q² limit: 1 (Q²₂ = −0.02 ≤
     0.05)"); with the noise guard, the rule's number and the guarded
     number both
   - **R²Y and Q² per ROI**: R²Y(cum) of the ROI means and Q²(cum), the same
     level, so they are comparable; the gap between them shaded, and drawn
     as it is when Q² exceeds R²Y (possible: PRESS can be below the RSS of a
     fit made on pixels)
   - **per component**: Q²ₐ (bars, per ROI, with the R1 limit *L* as a
     line), ΔR²X (bars, per pixel) and the Durbin–Watson value of the
     weights (line on its own axis); the legend names the
     level of each; noise components drawn gray
   - **per pixel**: R²X(cum) and R²Y(cum) over the drawn pixels, with a note
     that single pixels are noisy, so R²Y per pixel stays below the ROI value
4. `Distance` (`calibration-set-model-contract_v3.md` §7.5)
   - the calibration pixels' normalized DModX with DCrit (0.95) and the share
     above it next to the 5 % a 0.95 limit expects; bins up to the 99.5th
     percentile and the pixels above it as one overflow bar (count and
     largest value stated), so a long tail does not hide the distribution
   - their Hotelling T² with T²Crit (0.95), drawn the same way
   - per ROI: the share of its calibration pixels above DCrit (bars, colored
     by target value) and above T²Crit (markers), sorted from the largest
     DModX share, with the expected 5 % as a line; a bar selects its ROI

5. `Evidence` (since 2.0): is the model more than chance? Permutation test, CV-ANOVA,
   and CoeffCS and VIP with their jack-knife intervals
   (`calibration-set-model-contract_v3.md` §10). A button above the plots starts them in a
   background job with the chosen number of permutations; nothing starts by itself and
   nothing is stored. A plot that does not exist for the model says so
6. `Contributions` (since 1.10.2): which bands make an ROI different. Four plots, for a
   score, T², DModX and the predicted value, of the mean spectrum of the chosen ROI,
   compared with the calibration average or another ROI
   - as SIMCA 18: the difference in the model's scaled units times a weight. Score: |w*|
     of the component (PCR: |p|), divided by its length. DModX: the residual of the ROI
     times √R²VX(cum), whatever it is compared with. Predicted value: CoeffCS with its
     sign, divided by its length. T²: |Σₐ w*ₐ Δtₐ / var(tₐ)|, divided by its length;
     SIMCA's help does not say how its W*Range combines the components
   - R²VX(cum) of a band is Σₐ pₐ² var(tₐ) over its variance in the fitted pixels,
     read from the calibration spectra once per session (with a pixel subsample, all
     pixels of its ROIs); nothing is stored. When a calibration ROI was deleted, the DModX
     plot says that it needs it
   - an ROI selected anywhere is explained while the page is shown; the spectra are read
     only then, in a background job. The same plots explain a pixel of the prediction map
     (`Why?`)
7. `Compare` (since 1.10.2): two to five models of one target, one color each, chosen in
   the Models panel: RMSECV by components with the used number marked, CoeffCS,
   predicted against target value, and the error per ROI ordered by target value
   - from stored values only; models of different targets are refused
   - a line above the plots says when the models have different ROIs, target values or
     folds. Nothing is ranked, the metrics stay in the Models panel

A click on a point of the RMSECV or Q² curve of `Components` puts its number into the
Fit settings and fits nothing. Settings of another model are replaced by those of the
shown one first; changes made to its own settings stay.

**PCA and PLS-DA** (since 2.0) use the same pages. Where a plot needs a number to predict,
the same place shows what these models have, with its own title and help:

| Place | PCA | PLS-DA |
|---|---|---|
| Predicted vs target value | R²X of each component | classes in cross-validation: the confusion table per ROI |
| Residuals | scores of components 1 and 3 | sensitivity and specificity per class |
| Target distribution | per ROI: pixels above T²Crit against pixels above DCrit | ROIs per class |
| RMSECV vs components | R²X(cum) | ROIs with a wrong class |
| R²Y and Q² | – | Q² over all classes |
| CoeffCS | – | a curve per class |

Scores and ROI bars of a PLS-DA are colored by class, with the colors of the class map.
A plot that a type does not have says so in its place.

Every model stores every diagnostic of pages 1 to 4 that its type has; there are no "refit"
placeholders. A value that is not defined in a case (NaN, e.g. DCrit when
K − A < 1 or RMSEE (per ROI) when R − 1 − A < 1) or missing is shown as "–"
in its place, with the reason where it is known; the pages never fail on
missing display data (`project-schema-contract_v3.md`, Core and display
data).

The `Fit` page is shown after a fit and when a saved run is opened. The page
labels are not contract-frozen; their order and content are. New diagnostics
add slots or pages and must not displace `Predicted vs target value` from the
first slot of the first page.

### Summary column

Must contain:

- fit summary (with the verdict in its first line)
- calibration-set summary
- the metrics per ROI and per pixel

Required v3 secondary diagnostics, shown as panels on the center pages:

- target distribution
- latent scores
- spectral diagnostics

### Levels: per ROI and per pixel

Every metric, axis, legend entry, CSV column and summary row names its
level:

- **per ROI**: computed over ROI means (the target, the folds and the
  reported model quality): R², Q², RMSECV (per ROI), RMSEE (per ROI), bias, RPD, the ROI T²
  ellipses, the per-ROI shares above the distance limits
- **per pixel**: computed over single spectra (the pixels the model is fitted on):
  R²X, R²Y over pixels, `pixel_*` metrics, DModX, T² and their limits

A number answering "how good is the model" is per ROI by default. A plot may
draw both levels only when its legend names the level of every element.

### Plot help

Every Model diagnostics plot has a help text (what is drawn, at which
level, how to read it, what a bad sign looks like), opened from the plot
header (Plot panel policy); the user guide carries the same text.

## Required fit summary

The fit summary of the `Model` workspace displays these fields of the model
shown:

- the verdict (`Model.verdict()`, Verdict below)
- target name, with its unit
- calibration set label
- model type
- number of components
- CV specification
- signal unit and preprocessing (the input contract's signal and the recipe)
- ROI count, and the number of datasets they come from
- pixel count

Readiness is not a summary field (engiNIR 1.6): before a fit, the Fit
settings say what the fit will use and warn about the fold groups, and the
Checks tab says what blocks the fit. Without a model the pages show their
empty state, which names the next action.

## Required metrics

v3 primary reported metrics must reflect ROI-grouped validation.

Required displayed metrics, in a *Per ROI* group:

- `R²`
- `RMSECV`
- `bias`

with `Q²`, `RMSEE`, `R²adj` and `RPD` when the run has them, and, for runs
that store them, a *Per pixel* group with the `pixel_*` metrics (`R²`,
`RMSECV`, `RMSEE`, `RPD`) and the pixel count. The `Predicted vs
target value` statistics name their level (per ROI). The fold
warnings of the run (`cv_spec/@warnings`) are shown in plain words as
checks of the model (`model.validation.<code>`: the Checks tab;
engiNIR 1.6, no longer a line of the fit summary), and the long values of
the fit summary (the validation scheme, names) wrap instead of being cut
off.

Metric definitions in v3:

- all primary metrics are computed from one aggregated cross-validated
  prediction per held-out ROI (arithmetic mean of that ROI's held-out pixel
  predictions), per `calibration-set-model-contract_v3.md`
- `bias = mean(y_pred - y_ref)` over those ROI-level pairs, so a positive bias
  means over-prediction; this matches the residual definition below and
  `enginir.validation.metrics.bias`
- `R²` and `RMSECV` are the coefficient of determination and root mean square
  error of cross-validation over the same ROI-level pairs
- the persisted metric keys are documented in `docs/hdf5_format.md`;
  `pixel_*`-prefixed variants are secondary per-pixel diagnostics and must be
  labeled as such wherever shown

Optional but recommended:

- `RPD`
- held-out ROI count

Forbidden v3 behavior:

- showing naive per-pixel validation metrics as the primary fit quality signal
- mixing ROI-level and pixel-level metrics without explicit labeling

## Required primary plot: predicted vs target value

The primary diagnostics plot must show:

- x-axis: target value of the ROI
- y-axis: cross-validated predicted ROI value
- one point per held-out ROI
- a 1:1 reference line

Required annotations:

- `R²`
- `RMSECV`
- `bias`

Recommended behavior:

- point selection should map back to the originating ROI in the project browser
- selected ROI should propagate to `Properties`

## Required primary plot: residuals

The residual diagnostics plot must show:

- x-axis: target value or predicted value of the ROI
- y-axis: residual (`y_pred - y_ref`)
- one point per held-out ROI
- a zero reference line

Purpose:

- expose bias trends
- expose heteroscedasticity
- expose nonlinearity not obvious in the `Predicted vs target value` plot

## Secondary diagnostics contract

### 1. Target distribution

Required content:

- ROI-level target distribution for the active calibration set

Purpose:

- reveal a narrow calibration range
- reveal imbalance or sparse target coverage

### 2. Latent scores

Required for PLS and PCR:

- scores plot in latent space
- default view: LV1 vs LV2

Required behavior:

- one point per ROI, not one point per pixel
- the ROI-level score is the arithmetic mean of the calibration scores of that
  ROI's fitted pixels (the drawn pixels with a pixel subsample, the kept pixels
  with DModX exclusion), computed and stored by the fit (`diagnostics/
  roi_scores`, sample-set-calibration-set-model contract §7.5); the viewer never
  reconstructs it from pixel counts
- an ROI without fitted pixels has no point, and the plot says how many
  ROIs that are
- ROI selection should be possible or at least inspectable
- the plot must label the scores as calibration scores, so that they are not
  mistaken for cross-validated scores

### 3. Spectral diagnostics

Required v3 spectral diagnostic families:

- regression coefficients
- loadings

Stored by every model (`calibration-set-model-contract_v3.md` §7.5):

- VIP (PLS)
- selectivity ratio (PLS and PCR)

What changes VIP and the selectivity ratio, and the docs must say so: the
number of components, the preprocessing (derivatives move importance to
the flanks of a band) and X scaling (the selectivity ratio only through the
fitted regression vector).

Required axis:

- x-axis: wavelength when available, otherwise band index

Purpose:

- explain what spectral regions drive the model
- support scientific interpretation, not only fit acceptance

## PLS-specific expectations

For `PLS`, the diagnostics contract must support these persisted quantities when
available:

- regression coefficients
- x scores
- x loadings
- x weights
- intercept
- component count
- spectral axis used for plotting

The UI must expose at minimum:

- `Predicted vs target value`
- `Residuals`
- `Scores`
- `Coefficients`

Recommended:

- `Loadings`
- `VIP`

## PCR expectations

`PCR` reuses the same diagnostics shell.

Required minimum plots:

- `Predicted vs target value`
- `Residuals`
- `Scores`
- `Coefficients` or reconstructed regression weights if exposed by the runtime artifact

Recommended:

- `Loadings`

The UI must not special-case PLS so heavily that PCR becomes second-class or
empty.

## Persistence contract

Diagnostics must reopen from a persisted `ModelRecord` without requiring refit.

Required persisted or reconstructable information:

- ROI-level target values
- ROI-level cross-validated predictions
- ROI-level residuals
- primary ROI-level metrics
- component count
- model type
- target identity
- calibration-set identity
- preprocessing / input-contract identity
- spectral axis for coefficient/loadings plots

Required when supported by the fitted backend artifact:

- latent scores
- coefficients
- loadings

Required as well (stored by every model): VIP (PLS), the selectivity
ratio, the component curve and the calibration distances.

Forbidden behavior:

- refitting the model just to render diagnostics for a saved `ModelRecord`

## Selection and coordination

The `Model` workspace must coordinate with the persistent project browser and `Properties`.

Required behavior:

- selecting a `ModelRecord` in the browser updates the diagnostics workspace
- selecting a plotted ROI point should update the browser selection and `Properties` when feasible
- browser selection remains authoritative when an explicit object is selected

## Empty and preflight states

If the user is not ready to fit, the `Model` workspace must still provide useful
diagnostic readiness information.

Required blocking/preflight states include:

- no target selected
- no ROIs with a value for the selected target
- invalid CV grouping
- reference correction or input-contract mismatch

Required UI behavior:

- show the blocking reason in the fit summary / readiness region
- do not launch a background fit job for obviously invalid runs

## Model report

Model > **Model Report...** writes the report of the model shown
(`method-contract_v3.md`, Reports) as one HTML file, with a permutation test and
jack-knife intervals when they are chosen, in a background job, and opens it in the
browser (since 2.0).

## Verdict

`Model.verdict()` condenses a model into one level, one sentence, its
reasons and the checks behind it (`headless-workflow-contract_v3.md`,
Guidance). The viewer shows the verdict; it does not compute one.

The thresholds were accepted by the user (2026-11-16). They apply to the
cross-validated figures of merit per ROI: RPD (SD of the values / RMSECV) and
Q² (`r2`).

| Level | Rule |
|---|---|
| `not_usable` | RPD < 1.5 or Q² < 0.5 |
| `good` | RPD ≥ 2.5 and Q² ≥ 0.8 and no open check of the model |
| `usable_with_care` | everything else: figures between the two rows, or good figures with an open check |

- A PLS-DA is judged by its balanced accuracy in cross-validation, per ROI:
  `not_usable` below 0.7, `good` from 0.9 without an open check (2.0). A PCA has no
  verdict: it predicts nothing that could be wrong.
- An open check lowers `good` to `usable_with_care`; it never makes a model
  `not_usable`.
- A model without these figures of merit is judged by its checks alone.
- The size of the calibration set enters as a check, not as a rule of this
  table: `model.calibration_size` (headless-workflow, Guidance) is open when
  the calibration set has fewer samples than ASTM E1655 asks for the model's
  components (24 for up to three, 6 (A + 1) above; a sample is a sample
  label, else an ROI), so such a model is at best `usable_with_care` (decided
  2026-12-12, engiNIR 1.9.3). The example project has 24 calibration tablets.
- The summary is "<Level>. RMSECV <value> <unit>, Q² <value>, RPD <value>."
  followed by one sentence: for `not_usable` the figure rule that failed,
  otherwise the first open check, or else the first reason.
  A dimensionless unit (`1` or empty) is not printed.
- The reasons list the figure rule that set the level first, then every
  open check.

## Non-goals for v3

This contract does not require:

- per-pixel diagnostic plots as the primary modeling view
- variable selection tooling
- multi-target modeling in one workspace
- editable plot compositions by end users: users can maximize and export
  panels, but cannot change which plot occupies which slot
- advanced dashboards of spectra outside the model

These may be added later, but the v3 shell must remain simple and reliable.

## Acceptance criteria

v3 is satisfied when:

- the `Model` workspace has a true diagnostics-first primary area
- `Predicted vs target value` and `Residuals` are present after fit
- PLS, PCR, O-PLS, PCA and PLS-DA all show meaningful secondary diagnostics
- reopened `ModelRecord`s render diagnostics without refit
- ROI-grouped validation semantics remain explicit in the UI
- fit readiness is visible before the user starts a background job
- every diagnostic is a plot panel on the required pages and can be maximized
  and exported as PNG, SVG and CSV
