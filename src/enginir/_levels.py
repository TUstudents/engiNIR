"""Shared levels: the detector read-out defaults, the binning factors and the significance
level of the model limits (a light module, importing nothing: the launcher's Preferences and
the typed project objects import it, so reading or writing a project loads no scikit-learn,
SciPy or pandas)."""

#: Black and white detector levels used when a dataset is converted to reflectance or
#: absorbance without reference spectra: the camera has corrected its counts with its own
#: dark and white reference, scaling white to this level. 3100 is the white-balance target
#: of the EVK Helios (Kestreleye) setting; it was 3500 before engiNIR 1.7.3. The viewer's
#: Tools > Preferences can change both.
DEFAULT_BLACK_LEVEL = 128
DEFAULT_WHITE_LEVEL = 3100

#: Spatial binning factors a dataset may use: ``k`` averages ``k x k`` blocks of frames
#: and rows (``enginir.io.bin_blocks``); 1 is no binning.
BINNING_FACTORS = (1, 2, 3, 4)

#: Significance level of the DModX and T² limits: SIMCA's default 0.95 (DCrit, T²Crit;
#: sample-set-model-run contract §7.2, prediction-runtime contract).
LIMIT_LEVEL = 0.95
