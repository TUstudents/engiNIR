"""
engiNIR top-level package.

`engiNIR` is the human-facing product name. The Python package name remains
``enginir``.

The package provides chemometric tools and project-backed workflows for
near-infrared spectra and hyperspectral imaging. The imports exposed here are
the high-level convenience surface for common loading, preprocessing, modeling,
and validation tasks.
"""

from __future__ import annotations

from importlib.metadata import PackageNotFoundError, version as _metadata_version
from typing import TYPE_CHECKING

from ._lazy import lazy_names
from ._logging import disable_logging, enable_logging
from .errors import EnginirError

if TYPE_CHECKING:  # the names below load on first use (PEP 562), see __getattr__
    from ._comparison import ComparedModel, ModelComparison
    from ._contributions import Contribution, Explanation
    from ._false_color import false_color_image
    from ._grid import GridCell, roi_grid
    from ._guidance import Check, Fix, Verdict
    from ._method import Method
    from ._tables import ValueChange, ValueImport
    from ._workflow import (ComputedFit, Dataset, Model, Prediction, Project, StoredPrediction,
                            read_frames, read_header)
    from .io import SpectralData, load_spectra
    from .io._audit import AuditEntry
    from .models import LDAClassifier, OPLSRegression, PCR, PLSRegression, SIMCA
    from .preprocessing import (Detrend, EMSC, MSC, PreprocessingRecipe, SNV, SavitzkyGolay,
                                Smoother)
    from .validation import cross_validate, kennard_stone, metrics_report

#: Public name -> the module it lives in. ``import enginir`` imports none of them, so a
#: program that only needs a few (the viewer's launcher) does not load scikit-learn,
#: SciPy, pandas or h5py before it needs them.
_LAZY = {
    **{name: "._grid" for name in ("GridCell", "roi_grid")},
    **{name: "._workflow" for name in ("ComputedFit", "Dataset", "Model", "Prediction", "Project",
                                        "StoredPrediction", "read_frames", "read_header")},
    **{name: "._comparison" for name in ("ComparedModel", "ModelComparison")},
    **{name: "._contributions" for name in ("Contribution", "Explanation")},
    **{name: "._guidance" for name in ("Check", "Fix", "Verdict")},
    **{name: "._tables" for name in ("ValueChange", "ValueImport")},
    "AuditEntry": ".io._audit",
    "Method": "._method",
    "false_color_image": "._false_color",
    **{name: ".io" for name in ("SpectralData", "load_spectra")},
    **{name: ".models" for name in ("LDAClassifier", "OPLSRegression", "PCR", "PLSRegression",
                                     "SIMCA")},
    **{name: ".preprocessing" for name in ("Detrend", "EMSC", "MSC", "PreprocessingRecipe",
                                           "SNV", "SavitzkyGolay", "Smoother")},
    **{name: ".validation" for name in ("cross_validate", "kennard_stone", "metrics_report")},
}

if not TYPE_CHECKING:
    __getattr__, __dir__ = lazy_names(__name__, _LAZY)

try:
    __version__ = _metadata_version("enginir")
except PackageNotFoundError:  # running from a source tree that was never installed
    __version__ = "0+unknown"

__all__ = [
    "__version__",
    # Project workflow, and what its methods return
    "Project",
    "Dataset",
    "Model",
    "Prediction",
    "StoredPrediction",
    "ComputedFit",
    "Check",
    "Fix",
    "Verdict",
    "Contribution",
    "Explanation",
    "ModelComparison",
    "ComparedModel",
    "ValueImport",
    "ValueChange",
    "AuditEntry",
    "EnginirError",
    "Method",
    "GridCell",
    "roi_grid",
    "read_header",
    "read_frames",
    "false_color_image",
    "PreprocessingRecipe",
    # Logging
    "enable_logging",
    "disable_logging",
    # I/O
    "SpectralData",
    "load_spectra",
    # Preprocessing
    "SNV",
    "MSC",
    "EMSC",
    "SavitzkyGolay",
    "Detrend",
    "Smoother",
    # Models
    "PLSRegression",
    "OPLSRegression",
    "PCR",
    "SIMCA",
    "LDAClassifier",
    # Validation
    "cross_validate",
    "kennard_stone",
    "metrics_report",
]
