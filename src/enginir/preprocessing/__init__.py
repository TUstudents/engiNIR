"""Spectral preprocessing transformers.

All transformers follow the scikit-learn API (``fit`` / ``transform`` /
``fit_transform``) and can be combined in a :class:`sklearn.pipeline.Pipeline`.
Inputs are 2-D arrays of shape ``(n_samples, n_wavelengths)``; floating dtypes
(including ``float32``) are preserved.

Scatter correction
    :class:`SNV`, :class:`MSC`, :class:`EMSC`
Smoothing and derivatives
    :class:`SavitzkyGolay`, :class:`Smoother`
Baseline removal
    :class:`AsLSBaseline`, :class:`Detrend`
Band selection
    :class:`BandSelection`
Serializable pipelines
    :class:`PreprocessingRecipe` describes a preprocessing pipeline as a value
    object that is stored in project files and rebuilt for model fitting and
    prediction.
"""

from importlib import import_module
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:  # the names below load on first use (PEP 562), see __getattr__
    from .baseline import AsLSBaseline, Detrend, Smoother
    from .derivatives import SavitzkyGolay
    from .recipe import PreprocessingRecipe
    from .scatter import EMSC, MSC, SNV
    from .selection import BandSelection

#: Public name -> its module. A recipe read from a project file loads only ``recipe``; the
#: transformers (SciPy, scikit-learn) load when one is used.
_LAZY = {
    **{name: ".baseline" for name in ("AsLSBaseline", "Detrend", "Smoother")},
    "SavitzkyGolay": ".derivatives",
    "PreprocessingRecipe": ".recipe",
    **{name: ".scatter" for name in ("EMSC", "MSC", "SNV")},
    "BandSelection": ".selection",
}


def __getattr__(name: str) -> Any:
    module = _LAZY.get(name)
    if module is None:
        raise AttributeError(f"module 'enginir.preprocessing' has no attribute {name!r}")
    value = getattr(import_module(module, __name__), name)
    globals()[name] = value  # resolved once
    return value


def __dir__() -> list[str]:
    return sorted({*globals(), *_LAZY})


__all__ = [
    "AsLSBaseline",
    "BandSelection",
    "Detrend",
    "EMSC",
    "MSC",
    "PreprocessingRecipe",
    "SNV",
    "SavitzkyGolay",
    "Smoother",
]
