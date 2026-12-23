Viewer
======

``enginir-viewer`` is a desktop application for hyperspectral images, built
on PyQt6 and pyqtgraph. It runs the whole workflow interactively in three
workspaces and stores every step in a project file through
:class:`enginir.Project`, so a project edited in the viewer and one written
from Python follow the same rules. :doc:`/viewer_architecture` describes
how it is built, for developers.

Starting
--------

.. code-block:: bash

   enginir-viewer                                     # welcome screen with recent files
   enginir-viewer scan.eiff                           # open a scan
   enginir-viewer scan.eiff --dark dark.eiff --white white.eiff
   enginir-viewer scan.eiff --project project.h5      # scan and project together
   enginir-viewer project.h5                          # a project on its own
   enginir-viewer --version
   python -m enginir.viewer project.h5                # the same, from a Python environment

The welcome screen lists the recent files at once; a file that no longer
exists (or whose drive is not reachable) is grayed out a moment later. While
you choose, the viewer loads what it needs to open a file, so the first
project opens without that wait.

On Windows, ``enginir-viewer`` starts without a console window; its
messages (``--help``, ``--version``, errors at start) appear in a message
box, and the log file records the rest (:doc:`logging`).
``enginir-viewer-console`` is the same program with a console, for
diagnosis. A Start menu entry with the engiNIR icon:

.. code-block:: bash

   enginir-viewer-console --install-shortcut            # Start menu
   enginir-viewer-console --install-shortcut --desktop  # also on the desktop
   enginir-viewer-console --remove-shortcut             # remove both

The shortcut starts the installed viewer and carries the viewer's taskbar
id, so a viewer window pinned to the taskbar starts engiNIR again. Remove
the shortcuts before uninstalling engiNIR.

From Python:

.. code-block:: python

   from enginir.viewer import open_project, open_viewer, run

   viewer = open_viewer("scan.eiff", dark="dark.eiff", white="white.eiff")
   project_viewer = open_project("project.h5")
   run()  # blocks until the window closes; not needed in Jupyter

The welcome screen opens a scan, opens a project or creates a new one. Files
load in the background with a progress indicator.

On Linux the viewer picks the display system itself. Under WSL (Windows
Subsystem for Linux, WSLg) it uses Wayland, so menus stay in front of the
window; Qt draws the title bar with the engiNIR icon. WSLg leaves a
drop-down list on screen after you choose an item (a WSLg fault, reported as
microsoft/wslg#1522); the viewer works around it, so lists close as usual.
On other Linux
desktops that offer both Wayland and X11 it uses X11. To choose yourself, set
``QT_QPA_PLATFORM``, for example ``QT_QPA_PLATFORM=xcb enginir-viewer`` for
X11.

Window
------

.. image:: /_static/screens/window_model_light.png
   :alt: The engiNIR window in the Model step: menus, workflow strip, Project and
         Properties on the left, the diagnostics in the middle, the
         Fit settings on the right, Checks at the bottom.
   :width: 100%

From top to bottom:

- **Menus** hold every action: File, Edit, View, Project, ROI, Model, Predict
  and Help. The most used have shortcuts: **Ctrl+O** opens a project,
  **Ctrl+D** adds a dataset, **Ctrl+1** to **Ctrl+5** go to the steps of the
  workflow strip (also **View > Go To**), **F5** fits, **F6** predicts ROIs,
  **F7** predicts a map, **Ctrl+T** opens the ROI table, **Delete** deletes the
  selected ROI on the image or the mosaic. **Help > Keyboard Shortcuts** lists
  them all; **Help > User Guide** opens this guide and **Help > Report a
  Problem...** a new GitHub issue, with the log file to attach.
- **The workflow strip**: Data → ROIs → Values → Model → Predict, the order
  in which a project is built. A click opens the step. Each step shows its
  state: a tick when done, or a warning with the number of open checks in a
  round badge (the Checks tab lists them).
- **Left:** the **Project** tree (datasets, reference corrections, ROIs,
  targets, values, models, predictions, each with the number of its objects)
  above **Properties** of the selected item, as a table. Items show their
  names, sorted; the id of an object is in its tooltip and at the end of
  Properties, whose tooltip shows long ids in full.
- **Middle:** the pages of the step. In Model the fit summary starts with
  the **verdict** of the shown model (good, usable with care, not usable);
  its tooltip gives the reason, and the Checks tab lists what to act on,
  e.g. fewer calibration samples than ASTM E1655 asks for the model's
  components (24 for up to three, 6 (A + 1) above; ROIs with one sample label
  are one sample). A designed calibration set can need fewer (E1655 §17.6);
  the model then stays at "usable with care" with that reason.
  The summary also names the signal and preprocessing of the model and the
  number of datasets its ROIs come from.
- **Right:** the **settings** of the step, every option in one column: View
  settings (Data, ROIs, Values), Fit settings (Model), Prediction settings
  (Predict). **Fit Model** stays in view under the Fit settings.
- **Bottom:** **Checks**, **ROI table**, **Models** and **Log** as tabs.
  Checks lists everything engiNIR checked, with a button for the fix (the
  checks that passed are one row, **Show** unfolds them); Models
  lists every model with RMSECV (per ROI), Q², RPD, validation and verdict.
  The panel is low; while the **ROI table** is in front it takes about 40 % of
  the window. Leaving the Values step brings **Models** to the front on
  Model and **Checks** everywhere else.
- **The status strip** names what the step works on: project, dataset and
  signal in Data, ROIs and Values (with frame, row and band of the crosshair
  on the Dataset page), the model with its target and calibration set in
  Model, the map in Predict. The right end of the workflow strip names the
  project and the model shown in every step.

The checks and verdicts come from :meth:`enginir.Project.checks` and
``Model.verdict()`` (the models of a project, :doc:`workflows`); a script sees the same.

The window is made for 1920 × 1080 and keeps everything at 1536 × 864. On a
smaller screen choose a smaller **Interface scale** in **Edit > Preferences**.
Docks can be resized and closed (**View** brings them back); they stay in
their places. **View > Reset Layout** restores the default.

.. image:: /_static/screens/window_predict_compact.png
   :alt: The Predict step at 1536 × 864 before the first prediction, inviting
         Predict ROIs; dark theme.
   :width: 80%

**The example project** (first button of the welcome screen, or **File > Open
Example Project**) has five synthetic tablet scans with fitted models:
each calibration scan holds tablets with different numbers of layers and a binder
from one of two suppliers, and each tablet is its own sample. A PLS and an
O-PLS predict the layers, a PLS-DA tells the suppliers apart, and a PCA
shows the spectra without either. One tablet is cracked and excluded with that
reason; **Project > Audit Trail...** shows it. The project opens with one open check, in the Predict
step: the prediction tablet P_T4 lies outside the model (**Go to ROI**
shows it). A prediction ROI that the newest model cannot predict at all (its
dataset has another source format or a reference correction the model cannot
use) is named in a check of its own, with the reason. It is
created on first use in the settings folder; the fastest way to see how
everything works.

**Preferences** (Edit > Preferences) set the theme (dark, light or follow
the system; **View > Theme** changes the same setting), the interface scale, the plot help, the folders the project and
dataset file dialogs start in, the defaults of the Fit and Prediction
settings, the PNG resolution of exports, the threads of a fit and the log
level (INFO by default): the **Log** tab shows that level and above at
once, the log file from the next start. **Data and paths** also shows the drive mapping applied to
stored paths (``Z:\…`` ↔ ``/mnt/z/…``); it is automatic. They belong to you,
not to a project: a model stores what it was fitted with.

**Help > About engiNIR** shows the version, how to cite engiNIR (with its
DOI) and the link to its GitHub repository.

A project opened without a scan shows its stored objects in every
step; drawing ROIs needs a scan. **Project > Rename Dataset...** gives a
dataset a short name ("Layer 7") that is shown instead of its file name.
**Project > Remove Dataset...** removes a dataset without ROIs, with its
reference corrections; the file on disk is not touched and can be added
again, e.g. with another binning. A dataset that ROIs, a calibration set or
a stored prediction refer to is not removed; the message names them.

**Project > Audit Trail...** lists every change of the project: when, by which account on which computer, what it
was before and after, and why. The filter finds an ROI, a user or a word of a reason;
**Export...** writes the list to Excel or CSV. engiNIR asks for a reason when you change or remove a
target value that a model was fitted with, exclude an ROI, remove an ROI that a model used, or
retire a model. The line above the list says whether the trail holds together
(:doc:`regulatory`).

**ROI > Exclude ROI...** takes the selected ROI out of the work, for example one that stands
apart in a score plot because the tablet is broken. The ROI and its values stay in the project,
the next fit leaves it out, and it counts in no RMSEP. In the ROI table, **Set** does the same
and undoes it.

**Model > Rename Model...** renames a model. **Model > Retire Model...**
keeps a model as a record that predicts no more, with the reason: it
moves to **Retired models** in the Project tree (Properties shows the date,
the reason and what was kept), leaves the Models panel and Predict's
choices, and loses its per-pixel diagnostics, most of its size. It cannot be
undone; refitting it gives the same model again as a new model. The project
file shrinks only with **File > Compact Project...**, which rewrites it
without the space that retired models, removed datasets and deleted ROIs
left.

Explore
-------

The **Spatial Image** canvas is the center of Explore: click a pixel to move
the cursor there, pan and zoom, and draw ROIs. Docked panels show the data at the
cursor:

.. list-table::
   :header-rows: 1
   :widths: 20 60 20

   * - Panel
     - Shows
     - Dock
   * - **Histogram**
     - intensity distribution of the current frame
     - left
   * - **Sensor Frame**
     - the current frame (rows × wavelengths, or bands), processed
     - Dataset page, beside the image
   * - **Spatial Profile**
     - the value of each row at the selected band, upright, with a draggable
       row line
     - Dataset page, beside the Sensor Frame
   * - **Spectral Profile**
     - the spectrum at the selected row, with a draggable band
     - Dataset page, below

**Image**, in the settings, chooses what the Spatial Image shows:

- **False color:** three raw bands, for finding the samples;
- **Band:** the band selected in the Spectral Profile, in the chosen signal and
  preprocessing;
- **Band area:** the area of the signal between two wavelengths above the straight line
  that joins them, without preprocessing, for example around an absorption band
  of a coating.

- **Similarity to ROI:** how much the shape of a pixel's spectrum is like the mean spectrum
  of an ROI, from -1 to 1. The ROI may lie in another dataset with the same wavelengths,
  for example a scan of the pure substance;
- **PCA score:** the pixels' scores of one component. The PCA learns **of the ROIs** of this
  dataset or **of the whole scan**; with the whole scan the first component is often only
  the difference between samples and background.

For the last two the Spectral Profile shows a dashed curve: the spectrum compared with, or
the loading. A color bar gives the values, the status line the value under the cursor, and the ⋯ menu
exports all of them as CSV. The ROI table shows the mean, SD, smallest and largest value of
each ROI, so you see whether the empty tray scores like the product. The colors span the
2nd to the 98th percentile, without the frames of the references. The image is relative: it shows where a
substance is, not how much, and two substances with bands at the same place cannot be
told apart. MSC and EMSC use one reference for the whole image, while the Sensor
Frame uses one per frame, so their values can differ. In Python:
``dataset.image(area=(1180, 1240))``, ``wavelength=1210``, ``similar_to="pure wax"`` or
``component=1, rois=["T1", "T2"]``.

**Axis > mm** shows the scan in mm and in true proportions, so a round tablet looks round.
Enter two sizes: **Frame size** is the distance from frame to frame (belt speed over frame
rate), **Row size** the distance from row to row (the width the camera sees over its number of
rows). They are stored with the dataset and also used by the prediction map and the exported
images. With **pixel** the image fills its panel.

Every plot has a header with its title, a maximize button and a ⋯ menu that
saves the current view as PNG or SVG, exports the values as CSV or Excel, or
copies the image. An image or a prediction map is exported with every frame and row, also
where the screen shows only every n-th. The Spatial Image and the Spectral Profile maximize within
Explore. A docked plot floats over the whole window instead. The same
button, a double-click on the header or ``Esc`` restores it. The CSV records
the project, the dataset, the signal unit and the frame, row or band shown.

The controls set what the panels show:

- **Signal**: raw counts (DN), reflectance or absorbance. The project keeps
  the raw counts of every ROI with its references or detector levels, so any
  of them can be computed at any time. Only the signals the shown dataset
  can give are enabled: a file added as raw counts gives raw counts (DN) only, an already
  corrected file has no raw counts. Your choice is kept when you show another dataset that can give it.
- **Smoothing and derivatives**: Savitzky-Golay smoothing, first or second derivative, with
  window and polynomial order. As in SIMCA, the first and last half-window
  bands have no full window and are left out: they are blank in the spectrum
  and the sensor frame, and the model uses the remaining bands.
  The window goes up to the dataset's band count. If the preprocessing
  does not fit the shown dataset (a band range outside its wavelengths, for
  example), the frame is shown without it and the panel says why.
- **Scatter correction**: SNV, MSC and EMSC, combinable.
- **Baseline**: Detrend, with its polynomial order.
- **Axis**: wavelength or band index; pixels or millimeters.

The preprocessing and the axis settings stay when you show another dataset.

Processing is always applied in the same order as in model calibration: signal
conversion, then smoothing and derivatives, then scatter correction (SNV, MSC,
EMSC) and detrend.
AsLS baseline correction, which comes before smoothing and derivatives, is available in
scripts only (:class:`~enginir.preprocessing.PreprocessingRecipe`); a model
fitted with it shows "AsLS" in its name, and **Load Model Settings** keeps it.

To record calibration data:

1. Create or open a project (**File > New Project...** or **Open Project...**). A new project
   gets the ``.h5`` extension even when you type the name without it.
2. Define the target to model with **New Target...** (a name and a unit, e.g.
   ``API`` in ``% w/w``; or **Classes** with their names, e.g. suppliers), or choose an existing one with **Targets...**.
3. Click **Add ROI** and drag a rectangle on the Spatial Image.
4. Name the ROI and, optionally, enter its target value.

For a tray of samples, **Add ROI Grid** creates them in one go. The dialog
opens at once with the defaults from **ROI > ROI Grid Defaults** and
lays out equal ROIs in pixels, with x along frames and y along rows:

- **Number**: columns (x) and rows (y).
- **ROI size**: the width and height of every ROI. Choose it smaller than a
  well to keep sample edges out.
- **Origin**: the smallest frame and row of the grid, which is the top-left
  corner of the first ROI (A1). On a dataset shown flipped, A1 is the
  top-left ROI as shown and the origin stays the grid's smallest frame and
  row (see **Display** in Add Dataset, below).
- **Spacing**: the gap between neighboring ROIs; the dialog shows the
  resulting pitch and the frames and rows the grid covers.
- **Names**: a pattern from the list (``{name}-{row}{column:02d}`` gives
  ``Layer 7-B04``; ``{n:03d}`` numbers them) or your own, and the order. The
  dialog lists the placeholders: ``{name}`` is the dataset's name (**Project >
  Rename Dataset...**), or its file name when it has none; ``{file}`` the file
  name; ``{folder}`` the name of the file's folder; ``{row}``, ``{column}``
  and ``{n}`` the position. Name the datasets first when their files share a
  name (every Kestreleye scan is ``stream_hsi.h5``).

The grid is drawn on the image while you type. Click a cell button to mark
an empty position (**Select all** / **Select none** help with sparse trays);
empty positions keep their names, so B04 stays B04. ROIs outside the image are
drawn red and must be moved, shrunk or marked empty before **OK**. Names may
repeat ROIs of other datasets, for example when every scan is called
``stream_hsi.h5``: ROIs are told apart by their id and dataset, and the
dialog only says how many names repeat. **OK** stores all ROIs, or none if
one of them cannot be stored. Each ROI records its grid position and the grid
layout.

Changes in the dialog apply to that grid only: the next grid starts from the
ROI Grid Defaults again. Set them once for your tray holder in **ROI >
ROI Grid Defaults**, or press **Make defaults** in the grid dialog to keep
the current values for every new grid (stored in your user settings).

The ROI is stored at once with its raw spectra, its dark and white reference
pixels and the reference correction in use, and appears in the browser. The status bar
confirms each write, for example "✓ ROI 'tablet 3' saved to project".
**Delete ROI** removes the selected ROI; **Export ROI Spectra...** asks for the signal, for pixels or ROI
means and for the preprocessing, and writes a CSV file or an Excel workbook that names
them, with the ROI's id (``sample_id``), name and dataset in every row. A calibration ROI needs data in every pixel: one with masked pixels
(NaN, or the ENVI ``data ignore value``) is not stored, and the message says how
many it has. Draw it smaller, or make it a prediction ROI.

A project can collect ROIs from several datasets. The image shows only the
ROIs drawn on the dataset it displays; the browser lists all ROIs of the
project. Attaching a dataset the project does not know yet is not a
mismatch. The viewer warns only when a registered dataset has changed (a
different format, shape or wavelength axis), and names the ROIs drawn from
it.

The **Project ROIs** tab of Explore shows every ROI stored in the project,
from the project file alone; the datasets are not needed:

- **ROI mosaic:** each ROI's stored pixels are redrawn as a tile, one block
  per dataset, with its name and the value of the target selected in Model.
  The tiles sit in a compact grid: the rows and columns of the ROI grid that
  made them (an empty well keeps its place), or for ROIs drawn by hand, rows
  and columns in scan order. Each tile is outlined in the color of its value,
  on the scale of the ROI mean spectra (gray without a value). Labels leave
  out what all shown ROIs share (``API_10p_L1_01`` becomes ``L1_01``);
  text grows and shrinks with the tiles when you zoom. In a wide view the
  blocks stand beside each other. **View** in the plot
  header shows the tiles at their positions in the scan instead, and
  stretches the contrast of each dataset on its own instead of all tiles
  together (the default, for comparing samples). A dataset filter narrows
  the mosaic down.
- **ROI mean spectra:** one line per ROI on its own dataset's wavelengths,
  colored by that value (ROIs without a value in gray).
- **Selected ROI pixels:** the median and the 5–95 % band of the selected
  ROI's pixels.

The spectra use the signal unit and preprocessing chosen in Explore. Each
ROI is converted with its own stored references, by the same function the
model fit uses. In **Raw counts (DN)** you see the stored counts. ROIs that cannot be
shown in the chosen unit, for example raw counts without references in
absorbance, are counted in the tab's status line.

The Spatial image, the Sensor Frame and the Spatial Profile sit side by side
and share the rows of the scan: zooming the image zooms the other two, and
the selected row is one line through all three. The Spectral Profile is
below. **View > Sensor Frame**, **Spatial Profile** and **Spectral Profile**
show or hide them; each one's header maximizes it on the page (Esc
restores). These plots and the Histogram dock belong to the Dataset tab: on
Project ROIs they are hidden, and they come back as you left them.

A project with ROIs opens on this tab. Clicking a tile selects the ROI
everywhere; double-clicking it opens its dataset with the ROI selected.
**ROI > Find ROI...** selects one by its name; ROIs that share a name are
listed with their dataset.
Tiles and spectra load in the background, and only while the tab is shown.
When images cannot be read (a network drive that is gone), the status line
counts them; opening the tab again tries once more.

Model
-----

Model shows the selected model and its diagnostics:

- summary cards for target, calibration set (its ROI count and preprocessing),
  model (by name), components, cross-validation (for example "7 folds,
  round-robin over 20 samples"), ROI and pixel counts; **Metrics per ROI**
  (R²Y of the fit, Q² = the cross-validated R², RMSEE (per ROI), RMSECV (per ROI), bias, RPD) and
  **Metrics per pixel** (the same over single spectra, which are noisier); and
  a warning when the validation is likely optimistic (see
  :doc:`fit_specification`)
- a **?** button in every plot header that explains how to read the plot
  (:doc:`model_plots` collects these texts)
- the **Fit** page: predicted vs reference (with R², RMSECV (per ROI), bias, and RMSEE (per ROI)
  and adjusted R²; a unit of ``1`` is not repeated after each number),
  residuals, the distribution of target values (one bar per value when
  there are at most 12 distinct values, as for levels 1, 4, 7, 10), and the
  calibration scores of the first two latent variables with Hotelling T²
  ellipses at 0.95 (dotted) and 0.99 (dashed); one point per ROI, the mean of
  the pixels the model was fitted on (the drawn pixels with a pixel subsample,
  without the excluded ones). There are two pairs of ellipses, named in the
  legend. The gray **pixel** ellipses are the limits for single calibration
  pixels; an ROI mean averages thousands of pixels and sits well inside
  them. The colored **ROI** ellipses are computed from the ROI means (centered on them and tilted with their covariance, with
  limits for the number of ROIs, from 4 ROIs): an ROI outside them is
  unusual among the ROIs. Models fitted with an earlier version show no
  scores until they are fitted again
- the **Spectral** page: the regression coefficients, the scaled
  coefficients (CoeffCS) and the loadings of the first three latent variables,
  to see which components are concentration and which are physics (scatter,
  particle size); below them VIP (PLS) with lines at 1.0 and 0.8 and the
  mean spectrum shaded behind, VIP sorted from the largest value with the top
  bands labeled, and the selectivity ratio (PLS and PCR); see
  :doc:`band_selection`. Plots over wavelength leave a gap where a band
  selection leaves out bands
- the **Components** page, four plots that name their level: RMSECV (per ROI) with
  its standard error and RMSEE (per ROI), per ROI, with the model's number and every
  rule's suggestion with the number that decided it (and what the noise
  guard changed); R²Y and Q² per ROI, with the gap between them shaded; each
  component on its own (Q²ₐ per ROI, ΔR²X per pixel, the Durbin–Watson value
  of its weights; noise components gray); and R²X and R²Y per pixel.
  **Load Model Settings** fills the Fit settings with the model's settings, including
  its signal unit, to try another number
- the **Distance** page: the distance to the model (DModX) and Hotelling T²
  of the calibration pixels, with their 0.95 limits and the share above them.
  A 0.95 limit expects 5 % of the pixels above it; much more means the
  pixels are not one homogeneous population. The histograms show bins up to
  the 99.5th percentile and the rest as one gray bar, with the largest value
  stated. Below them, **Pixels Above the Limits, per ROI** shows for every
  ROI the share of its pixels above each limit, sorted from the largest, with
  bars colored by the target value: ROIs whose spectra the model does
  not describe (a different substrate, saturation, drift along a scan) stand
  out there. Click a bar to select the ROI.
- the **Evidence** page: whether the model is more than chance. **Test** starts a permutation
  test, CV-ANOVA and the 95 % intervals of the coefficients and VIP (:doc:`validation`)
- the **Contributions** page: which bands make an ROI different in a score, T²,
  DModX or its predicted value, compared with the calibration average or
  another ROI (:doc:`model_plots`)
- the **Compare** page: two to five models of one target side by side. Select them
  in the **Models** panel and press **Compare**
- for a **PCA** and a **PLS-DA** the pages show what these models have instead: the R²X of the
  components, the scores and the distances per ROI; or the classes in cross-validation, with
  sensitivity and specificity (:doc:`model_plots`)
- click a point to select its ROI
- click a point of the RMSECV or Q² curve on the Components page to put that number of
  components into the Fit settings; **Fit Model** then fits with it

Each plot has a header with its title. The maximize button, or a double-click
on the header, makes the plot fill the page; the same button, a double-click
or ``Esc`` restores it. The ⋯ menu saves the plot as PNG or SVG (300 dpi,
light background) or copies it to the clipboard. **Export CSV** writes the
plotted values. The CSV starts with ``#`` lines that record the project,
model, calibration set, recipe, components and cross-validation it came from.

**Model > Model Report...** writes a report of the shown model as one HTML file and opens it in
the browser, which prints it to PDF (:doc:`method`).

**File > Export Plots...** saves every plot of the current workspace (PNG and
CSV, named by plot) into one folder. That includes Model pages you have not
opened. A maximized plot stays maximized the next time the viewer opens, and
**View > Reset Layout** restores the default layout.

The viewer has a dark and a light theme (**View > Theme**). Both use the orange
of the engiNIR icon for the current tab, the default button, selections and
the image crosshair; data use cool colors, so a plot never competes with the
window around it. Target values and predictions are colored with viridis
(perceptually even, readable with color-vision deficiencies), distances and
uncertainty with a heat scale from the icon's bands. Exported images always
use the light colors.

Target values are typed in the **ROI table**, opened from **Target
values...** in Model, from **ROI table** in
Explore, or from the View menu. It opens by itself with the Project ROIs
tab, as a tab of the bottom panel, and is not shown on the Dataset tab; opened there, it is the bottom panel's tab in front. Closing
or opening it on either tab is kept for that tab.

- One row per ROI (dataset, name, pixel count, **Set**, sample) and one
  column per target. A project without a target has no value column yet; the
  table says so, and its **New Target...** adds one (a name and a unit, e.g.
  ``API`` in ``% w/w``). **Set** is Calibration, Prediction or Excluded; a prediction ROI
  is a tablet to predict and is never used to fit a model, an excluded one is used for
  nothing, and its tooltip shows the reason. The dataset
  column shows the data file's name without its folder (the ROI name tells
  the sample); its tooltip shows the folder. Rows stay grouped by data file,
  also when several files share one name.
- **Sample** names the physical sample an ROI was taken from. Give the same
  label to ROIs from one sample (for example three regions of one tablet),
  so that a fit can hold them out together. Labels are text; surrounding
  spaces are removed and an empty cell means the ROI is its own sample.
  **Ctrl+V** pastes a column of labels.
- It opens on the ROIs of the page and the target selected in Model: the
  shown dataset on the Dataset tab, the datasets chosen on the Project
  ROIs tab, all datasets in Model and Predict. The filters choose a dataset, or only ROIs that still lack a value.
- A target with classes offers them in a drop-down in each cell; pasted names must be among
  them.
- Type a value and press **Enter**: it is stored at once and the next row
  is edited. A decimal comma is accepted.
- Clear a cell to remove a value; the ROI is then left out of models for
  that target.
- **Ctrl+V** pastes a column of values downwards from the current cell. All
  values are checked first: one that is not a number, or more values than
  rows, writes nothing.
- **Import Values...** reads target values and sample labels from an Excel or CSV
  table with one row per ROI or per sample. The dialog matches the rows by ROI name,
  ROI id or sample label and shows the stored and the new value of every change
  before anything is written. A name that belongs to several ROIs is only
  used when you tick it; names without an ROI are listed. An empty cell changes
  nothing. An ROI table saved with **Export...** can be filled in and read back:
  only what you changed changes in the project.
- Selecting a row selects the ROI in the browser and on the image.
- The table works from the project file alone; the datasets are not
  needed.

The **Fit settings** in the Settings dock hold everything a fit needs, in
six parts that fold to their headers (a folded part says what it holds, for
example "all bands"): **Data** (the target, the signal unit and how many
ROIs the model uses), **Preprocessing** (it follows changes of the Explore
preview, but what the settings show is what the model is fitted with),
**Bands**, **Model** (PLS, PCR or O-PLS for numbers, PLS-DA for classes, PCA without a
target, and the number of components; :doc:`models`),
**Validation** (the folds and which ROIs are held out together under
**Hold out**: each ROI, ROIs with the same **Sample** label, or ROIs with
the same target value) and **Fitting**. **Fit Model** (F5) stays in view
under the settings and fits with what they show. The settings show those of
the selected model until you edit them; a line above the button then says
that they changed (also when you edit them while a fit runs: the fit uses the
settings it started with), and **Load Model Settings** shows the model's
settings again. **Bands** sets **Keep** and **Exclude**
ranges (``1100-1350, 1500-2300``, applied after every other step), with a
**Water bands** menu, **Select on plot...** to drag the ranges on the mean
spectrum of the target's calibration ROIs, and **Propose...** to run the band proposal
with nested validation and take its ranges (:doc:`band_selection`); the
Explore preview then shows the left-out bands as missing. **Components** takes a number, or **Auto**
to choose it from the component curve by a rule (one SE by default; also
lowest RMSECV (per ROI), Q² limit, F-test and Q² with look-ahead) with **Drop noise components**
(the noise guard, on by default; see :doc:`fit_specification`). In the
Validation part, **Auto** names the folds it makes for this calibration set. It
warns when the validation would be optimistic, for example when the ROIs of a
scan share one value but are held out in different folds. The
**Fitting** part sets how the
model is fitted: the same number of pixels from every ROI (at most the
smallest ROI, with a seed so the draw repeats), the scaling of X and Y, and
leaving out outlying pixels by DModX (level, one or two rounds, at most a
share of every ROI, unweighted or weighted as in SIMCA). **Properties**
in the Project dock shows these settings for a stored model, with its
algorithm, the excluded pixels per ROI and the flagged ROIs. The line under the target says how many ROIs the model uses, or why a fit
cannot run yet (its tooltip counts the ROIs with a value per dataset). The model uses all ROIs with a
value, from all datasets. Fitting again with the same target, ROIs and
preprocessing reuses the stored calibration set; the calibration set and preprocessing
are stored only together with a fitted model. Cross-validation keeps the
pixels of one ROI together (and, if chosen, the ROIs of one sample), and
reported metrics are per ROI: held-out pixel predictions are averaged per ROI
before RMSECV (per ROI), R², bias, RPD and RPIQ are computed. Until a model can be
fitted, the Checks tab and the Fit settings say what is missing.

Predict
-------

Predict works on project data only: the tablets to predict are ROIs marked
**Prediction only**, and a scan to predict is a project dataset.

**Mark the tablets.** Add the tray with **Project > Add Dataset...** and
choose its reference correction there, as for a calibration tray (the references of this
session, or the detector levels). Draw the tablets with **Add ROI** or **Add
ROI grid** and tick **Prediction only**; the choice is remembered for the
dataset. The **Set** column of the ROI table (Calibration, Prediction or Excluded, chosen
from a drop-down) switches an ROI later.
Prediction ROIs never enter a model fit, even with a value: a value they
have only gives the residual and the RMSEP (per ROI) of the prediction, an independent
test. They are dashed in the mosaic and in the ROI spectra.

**Predict ROIs...** predicts the prediction ROIs of one dataset or of all
of them with one or more models. It reads only the project file: each ROI's
stored pixels are converted with its own reference correction, exactly as the fit
converts calibration ROIs, and predicted with the model's recipe. The **Prediction
per ROI** plot shows each ROI's mean prediction (the reported value) with
the 5–95 % range of its pixels, one color per model, and the target value
(×) when the ROI has one. Each mean is written next to its dot. A ring marks
unusual spectra: a tablet with a larger share of pixels above the DModX limit
(0.95) than 90 % of the model's own calibration ROIs. The **ROI table** gets
columns per model while there are results: mean, SD, % excluded, % above
DCrit and residual (read-only, not stored); click a header to sort the
tablets, for example by predicted value. Its CSV is the per-ROI table: ROI, dataset, model, pixels, excluded pixels, mean, median,
SD, 5 % and 95 %, mean DModXPS and T²PS, shares above the limits, target value and
residual, with RMSEP (per ROI) and bias per model.

With a **PLS-DA** model the plot shows the share of each ROI's pixels per class, with the class of
the ROI above the bar; "none" means that most of its pixels lie outside the model. The map opens
on the layer **Class**, in the same colors, and leaves pixels outside the model empty. The
distribution counts the pixels per class. A **PCA** map shows the scores; choose the component in
the map's header.

**Exclude pixels above the DModXPS limit** (with its level) leaves glare,
exposed substrate and direct reflections out of every ROI statistic; the
statistics are recalculated at once, without predicting again. It starts as
the model was fitted: on at its level for a model fitted with DModX
exclusion, off otherwise. Next to the level, the Prediction settings shows the
DModX limit (DCrit) it gives for each model.

**Predict Map...** predicts every pixel of one project dataset with one
model and shows the results of its prediction ROIs, computed from their
stored pixels (so an ROI has the same numbers either way). The dialog names
the models and datasets, shows the chain the prediction applies (the dataset's reference correction, the model's signal unit and recipe, the model, and what
the model was trained with), and refuses a file that cannot give the model's
signal, with the reason: another instrument format, number of bands,
reference correction mode or signal unit. **Add dataset...** in the dialog opens the
Add dataset dialog, which says how the model's calibration scans were
corrected but never reuses their references; for an already corrected file it
starts with the unit the calibration files held. Choosing a model and a file
in the dialog reads nothing of the model. Wavelength values never block
a prediction; when they differ from the model's, the **Wavelengths** row
warns with the largest difference. Models with MSC or EMSC apply the
preprocessing state stored at calibration.

The map's color scale is the target's range in the model's calibration values,
the values it was fitted on (a value edited later does not change it);
predictions below and above it have their own colors (violet, pink), so the
substrate and other material the model never saw do not flatten the scale.
**Color scale** in the Prediction settings (or **Color limits...** in the map's ⋯
menu, as ``0.5; 1.2`` or ``0,5; 1,2``) sets your own limits, for one scale over a series of trays; the color
bar and the CSV record the scale. The prediction ROIs are outlined with
their mean; with the pixel exclusion on, excluded pixels are grayed. **Map** in
the Prediction settings turns the outlines and the graying off, and **Dim
outside ROIs** fades everything but the prediction ROIs, for a tray or print
bed whose background would otherwise dominate the map: the map stats, the
counts above the limits and the DModXPS and T²PS color scales then come from
the pixels inside the ROIs. The map keeps its size and place when you switch
the layer. Hovering the map
shows the pixel in the status line at the bottom of the window: its frame and
row, the prediction (and whether it is outside the color scale) with its
95 % interval, DModXPS with its level (for example ``DModXPS 1.7 (level 88.1 %, ...)``)
against DCrit (and whether the pixel is excluded), T²PS
and the prediction ROI under it. Hovering a tablet in the per-ROI plot shows its values there. The map header has the **Layer** selector (the
prediction, **DModXPS** and **T²PS**, with the pixels above the 0.95 limits
marked; the DModXPS color bar has a **level** scale on its left, with 50, 90,
95 and 99 % at their DCrit, the levels of the exclusion setting; levels outside
the bar's range, or too close to one already shown, are left out; and **Prediction interval**, the ± half-width of each pixel's 95 %
prediction interval with the pixels outside the model, which have none,
marked; see :ref:`prediction-intervals`), the output selector (models with several targets), **Pan**,
**Zoom** and **Reset View**. Large maps are shown as a preview that keeps
every n-th frame and row; the axes and the hover readout give the true
frame and row, and the CSV and Excel exports hold all of them. A value a model does not have is shown as "not available".

The **Prediction Distribution** histogram shows the pixels behind the per-ROI
numbers: the kept pixels of the prediction ROIs, one outline per model, and
it follows the pixel removal. Without ROI results, or with **Histogram: Whole
map** in the Prediction settings, it shows the pixels of the shown map. Map and per-ROI results always describe the same dataset: a map
of a file without prediction ROIs drops the earlier per-ROI results and says
so; the Predict map file list shows each file's prediction ROIs.

The summary on the right starts with one line naming what is shown (the dataset and the model), then groups the **Prediction ROIs** (RMSEP (per ROI) and bias per
model, refused ROIs), the **Chain** (signal unit and recipe, target, bands,
input), the **Scan** (reference correction, map shape and range, clipped reflectance
values) and the **Applicability** (share of pixels above the limits, the
median 95 % interval and the share without one, wavelengths). The per-ROI values are in the ROI table.

Predictions are not stored: the project keeps the datasets, their ROIs and
the models, and a prediction is a result to inspect and export. The last
three map predictions of the session are kept in memory, and each prediction
writes one entry to the log. Prediction streams through a scan in bounded
memory and reports its phase.

Projects
--------

A project of engiNIR 1 is converted when you open it: engiNIR asks, writes a copy named
"... (enginir-2.0)" next to it and opens that. The original stays as it is, and its models predict
the same in the copy (:doc:`io`).

A project collects ROIs from any number of datasets. **Project > Add Dataset...** adds a file to the
project in the same window. Its **Name** field gives the dataset a short name
("Layer 7"), shown instead of the file name and used by ``{name}`` in ROI grid
names; empty, the file name is shown (**Project > Rename Dataset...** changes it
later). The dialog asks how the file is corrected:

- **Dark and white references**, each from one of two places. **External white
  reference** (or dark) is another file: **All frames** of it are averaged, or
  only the range you give, where the white tile lies. **Frames in dataset** are
  frames of the scan you are adding, such as a white tile or shutter-closed
  frames at the start of the tray. The second plot shows both
  references across the camera rows. A **round white standard** covers all rows
  only in its middle frames; when the range includes others, a line under the
  plots names the frames that are even in every row: use those. The average is taken over the frames only: every camera row keeps its own
  dark and white spectrum, so rows with a different response to light are
  corrected. Detector levels are one value for all rows and do not correct
  that. All datasets of a model need the same white material, because every
  white counts as 100 % reflectance;
- **Same references as another dataset**, for one reference set per session;
- **Detector calibrated with dark and white reference levels**, black and
  white, editable: for a camera that has already corrected its counts with
  its own dark and white reference (EVK cameras do). The levels stored in
  the file, else those of **Edit > Preferences** (128 and 3100 by default,
  the EVK Helios white balance; 3500 before engiNIR 1.7.3). This is the
  preselected choice;
- **Raw counts**, without references or levels (only raw counts (DN) can be
  shown and modeled).

**Project > Reference Correction...** changes this choice later, for the dataset and all
its ROIs: they are corrected again and keep their pixels, names, target values and sample
labels. It is possible as long as no model uses the dataset. For a dataset with a model, add a
copy of the file as a new dataset.

A file that stores no wavelengths, only band numbers (a Kestreleye
``stream_hsi.h5``), gets a **Wavelengths** choice: band numbers, or a
wavelength table of its band count. The table of the Kestreleye camera
setting (176 bands, 1041.75 to 1589.5 nm) ships with engiNIR and is
preselected for such files; your own tables go in
``~/.enginir/wavelength_tables/``. A dataset added with band numbers gets
its wavelengths later with **Project > Set Wavelengths...**, together with its
ROIs; models fitted before keep their band numbers and predict as before.
The Checks tab offers the table for datasets that have band numbers.

An image file can be **binned**: **Binning** 2 × 2, 3 × 3 or 4 × 4 averages
blocks of frames and rows every time the file is read, before the reference
correction, so the image, ROIs, references and models all use the binned
pixels; raw counts stay raw counts. The reference frames you choose are frames
of the file as stored. The binning is fixed when the file is added: a file has
one binning in a project. A model predicts only scans binned like it: a scan
added from **Predict** gets the model's binning. In a map of a whole scan, the
blocks at the scan's own reference frames mix reference and sample frames.

A push-broom scan is recorded frame by frame along the stage, which is often
not how the samples look to you. **Display** in Add Dataset (**Flip
left/right**, **Flip top/bottom**; both turn the image 180°) shows the dataset
as you see the tray, and **Project > Dataset Orientation...** changes it
later. Only the display changes: the image, its ROIs, the sensor frame and
spatial profile, the Project ROIs tiles and the prediction maps are shown
flipped, and so are their PNG and SVG exports, while the file, ROIs, models,
predictions and CSV exports keep the recorded frames and rows, and so do the
axis numbers and the readout in the status line (a flipped axis runs right to
left or bottom to top). An ROI grid names its cells as shown, so A1 is the
top-left sample on screen; a grid drawn before its dataset was flipped keeps
its names, and the mosaic places its tiles as shown. New datasets start from
**Edit > Preferences** (Data and paths, "New datasets"); a scan added from
**Predict** starts as the model's calibration datasets are shown, when they
agree (``Model.calibration_orientation``; also for a model copied without its
ROIs).

While a dataset is read, the status bar shows how much of an HDF5 file is
read ("Loading dataset: stream_hsi.h5 (40 %)"); on a slow network drive a
scan can take a minute or more. The window stays usable meanwhile.

Storing ROIs, saving a fitted model and **File > Compact Project** write
megabytes into the project; on a network drive that takes seconds per ROI or
model. Meanwhile the window takes no input and, after a moment, a progress
window says what is written ("Storing 5 ROIs in the project…"); nothing can be
edited in that window until it has ended. Other windows stay usable, and an
edit made in another window of the same project meanwhile is kept in both. Small edits (a value, a sample label, the set of an
ROI, a name) show at once and are written in the background, in the order you
made them; if one cannot be written (the drive went away), a message says which
edits were not stored and the window shows the project as it is on disk.
Closing the window waits until the last edits are written. While a model is
fitted or a prediction runs, closing the window asks first: **Yes** stops it
(its result is not stored) and closes, **No** keeps the window and lets it
finish. Opening or creating another project in the window asks the same, and
a result never reaches another project than the one it was started in.

For a project on a network drive, engiNIR keeps a copy of the ROI pixels it
reads on this computer (in ``~/.enginir/cache``, at most 400 MB, the oldest
copies removed first). Stored ROI pixels never change, so from the second
session on the Project ROIs tab and the fits read them from the local disk.
**Edit > Preferences > Performance** shows the cache's size and clears it;
clearing loses nothing.

Before the first change of a session to a project on a network drive, engiNIR
copies the project to ``~/.enginir/backups`` and keeps the last three copies of
each project file, also of copies of a project (on a slow drive this takes
about half a minute; a progress window says so). If a lost connection ever damages the project, open the newest
backup (its name has the time in UTC) and save it under the project's name. A project and its scans on a slow network drive
(1-2 MB/s) are much faster on a local disk: copy them there (engiNIR finds
moved data files next to the project) and copy the project back when done.

The dialog asks for no signal unit: DN, reflectance and absorbance are
chosen in Explore and in the Fit settings. Only a file that already holds
corrected values (floating point) asks what it holds, reflectance or
absorbance.

The dialog plots the mean spectrum of the file in counts, from a few middle
frames, together with what the chosen reference correction uses: the mean dark and
white spectra with their share of saturated values, the references of the
other dataset, or the black and white detector levels. You can see where
the data lies between dark and white before you accept. Files with
floating-point values are taken as already corrected.

The dataset list in the Spatial Image header switches between the
project's files, as does a double-click on a file in the browser. Each file
is shown with its own reference correction and its own ROIs. A project opened
on another computer or platform finds its files by itself when they lie in
the same place relative to the project file, or on the same drive (``Z:\``
on Windows is ``/mnt/z`` in WSL); the tooltip of the dataset list shows the
path it is read from. This changes nothing in the project. The files are
looked for in the background, so a project on a slow or unreachable network
drive opens at once; until a file has been looked for, it is listed as
"(checking…)". A file that is not found is listed as
"(not found)"; its ROIs, values and models stay usable. Choosing it offers
**Locate file...**: the file you pick is accepted only if it is the same
dataset, with the same shape and wavelengths and, for every ROI, the same
pixels as stored in the project. Only the project's path to the file
changes; a different file is refused and nothing changes. When other files
are missing too and lie in the same new place, the viewer offers to locate
them as well; each is checked the same way.

A project with ROIs opens on the **Project ROIs** tab without loading any
dataset. The **Dataset** tab then loads the file you showed last for this
project (remembered in your user settings, not in the project).
**Add ROI** and **Add ROI Grid** work from anywhere: from the Settings, the
**ROI** menu, the Checks tab or the Project ROIs tab (which has both next to
its **Dataset** filter). Without an image shown, they switch to the Dataset
tab and show a dataset first (the one chosen in the filter, the one you
showed last, the only one, or the one you pick; in a project without
datasets, **Add Dataset...** opens), then start drawing or open the grid
dialog. Several
windows on one project stay in step: a value typed in one appears in the
others.

Drawing ROIs keeps the reference correction of the file. If you load other references
first, the viewer asks before new ROIs use them, and the ROIs drawn before
keep their own.

Datasets are shown by their file name. When several share a file name
(scans saved as ``stream_hsi.h5`` in different folders), each is shown with
the folder that tells them apart, e.g. ``stream_hsi.h5 (API 10% - nozzle…)``,
in the dataset list, the ROI table, the Project ROIs tab, the Fit settings
and the browser; the full path is the tooltip.

Every object in a project has a stable id, its identity. Names of ROIs,
targets and models are labels: you can rename them and they may repeat. The
viewer refers to everything by id, so repeated names never mix up ROIs, values
or models; where names may repeat it also shows the dataset or the id.

There is no save step: every ROI, value, calibration set and model is written when
it is made (predictions are not stored). ROIs and targets are identified by stable ids; names
are labels. Projects open metadata-first, so ROI spectra and model or
prediction arrays are read only when a plot or job needs them. To script
what the viewer does, use :class:`enginir.Project` (:doc:`workflows`).

Walkthrough: one model from several trays
-----------------------------------------

A typical calibration session scans several trays of samples, with dark and
white references recorded once. From an empty project to a model:

1. **Create the project.** On the welcome screen choose **New Project...** and
   pick where the project file goes. The window opens on Explore with no dataset.
2. **Add the first tray.** **Project > Add Dataset...** opens the file and
   asks for its reference correction. **Detector calibrated with dark and white
   reference levels** (the levels of Edit > Preferences) is preselected. If the tray has a white tile and shutter-closed frames,
   choose **Dark and white references** and pick them as **Frames in dataset**,
   or choose external reference files. Check the mean spectra and the share
   of saturated values, then **OK**: the dataset and its reference correction are
   stored together.
3. **Draw the samples.** Set your tray holder once in **ROI > ROI Grid
   Defaults** (rows, columns, ROI size, spacing). **Add ROI Grid** then
   shows the grid on the tray; correct the origin if the tray sits elsewhere,
   click empty positions, and **OK**. Every cell becomes an ROI named after the file and its position,
   e.g. ``tray01-B04``, with its raw pixels and the references of its rows.
4. **Add the next trays.** Repeat **Add Dataset...** and choose **Same
   references as** the first tray for the rest of the session, then draw their
   grids. The dataset list in the image header switches between the trays;
   each shows only its own ROIs.
5. **Enter the target values.** **Project > New Target...** (also in the
   ROI table and the Target dialog) defines the target with its unit (for
   example ``API`` in ``% w/w``) and opens the ROI table on its column.
   **Target Values...** opens the ROI table later:
   type each value and press **Enter** for the next ROI (also with **Only ROIs
   without a value**, where the filled row leaves the table), or paste a column from a spreadsheet
   with **Ctrl+V**. Cells left empty are samples without a value.
6. **Look at what you collected.** The **Project ROIs** tab shows every ROI
   of every tray, with its value, and the mean spectra colored by value in
   the signal unit and preprocessing chosen in Explore. An outlying spectrum
   or a misplaced cell shows up here; double-click its tile to see it on its
   tray.
7. **Fit.** In the Model step the **Fit settings** say how many ROIs have a
   value. Choose the signal unit, preprocessing, the model type, the number of
   components and the validation, then **Fit Model** (F5). The fit uses every ROI with a value from all
   trays; cross-validation keeps the pixels of one sample together.
8. **Come back later.** Opening the project shows the Project ROIs tab at
   once, without reading any tray. Values, models and predictions work even if
   the tray files are gone; a moved tray file is found again with **Locate
   File...**, which accepts it only if its pixels match.

The same session from Python is in :doc:`workflows`.

A table of spectra instead of images
------------------------------------

Spectra of single samples often come as one table: a row per measurement, with the
name, perhaps the laboratory value, and then one column per wavelength.
**Project > Add Dataset...** takes such an ``.xlsx`` or ``.csv`` file and offers
**Make the rows ROIs**:

- **ROI name** is a column of the table, **Sample label** another one or the same
  name, and the ticked columns of numbers become target values.
- Rows next to each other with the same name and values become one ROI. The same
  name elsewhere in the table is an ROI of its own with that name: a replicate.
  Values are never averaged.
- A preview says what will be made, for example "36 rows → 36 ROIs of 12 samples;
  API: 36 values". Text among the values is refused, with its row.
- When samples were measured more than once, **Hold out** in the Fit settings
  then starts with **ROIs with the same Sample label**, so a model is never tested with a
  sample it has seen.

From Python
-----------

The viewer state can be driven from code:

.. code-block:: python

   viewer.state.set_y_unit("Absorbance")
   viewer.state.set_preprocess_filter("sg_d1")
   viewer.state.set_sg_window(15)
   viewer.state.set_preprocess_snv(True)
   viewer.export_csv("rois.csv")

Another application (a status window on a production line, say) can show
predictions as the viewer does, with the viewer's own widgets and look:

.. code-block:: python

   from enginir import false_color_image, roi_grid
   from enginir.viewer import (FalseColorCanvas, PredictionMapWidget, apply_theme,
                               ensure_app)

   app = ensure_app()
   apply_theme(app)                          # before creating widgets; the user's saved mode

   canvas = FalseColorCanvas()              # the scan, as in Explore, with a layout on it
   canvas.set_image(false_color_image("layer_017/stream_hsi.h5",
                                      wavelengths="Kestreleye 176 bands"))
   canvas.show_cells(layout, colors={"A01": "#d62728"})
   canvas.cell_hovered.connect(print)        # the cell under the cursor, "" outside

   maps = PredictionMapWidget()              # Prediction, DModXPS and T²PS, as in Predict
   maps.show_maps(prediction.map, dmodx=prediction.dmodx_map, t2=prediction.t2_map,
                  unit="%", dcrit=prediction.diagnostics["dcrit_095"],
                  t2crit=prediction.diagnostics["t2_crit_095"], color_range=(80, 120),
                  excluded=prediction.excluded_pixels(),   # grayed, as in Predict
                  regions=layout,                          # the rest faded
                  limit_args=prediction.limit_args)        # levels on the DModXPS bar

``excluded`` grays the pixels the statistics leave out on the Prediction
layer; ``regions`` fades everything outside the layout's cells and computes
the stats line, the counts and the diagnostics scales inside them.
``limit_args`` (the model's *N*, *K*, *A*) adds a level scale to the DModXPS
color bar, as in Predict: 50, 90, 95 and 99 % at their DCrit, so a DModXPS
reads in the terms of the exclusion level
(:func:`~enginir.validation.dmodx_level` gives the level of any value).
``show_maps`` takes plain arrays, so maps read back from the application's
own records show the same way. ``maps.header_widgets()`` are the layer
selector and the pan, zoom and reset buttons, for the application to place
above the map. These names follow semantic versioning
(:doc:`/api/viewer`, Widgets for other applications); the rest of the
viewer's classes may change in any release.

See :doc:`logging` for log output in scripts and notebooks.
