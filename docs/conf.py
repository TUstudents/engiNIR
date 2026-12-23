"""Sphinx configuration for the engiNIR documentation set."""

import logging
from pathlib import Path
import sys
import tomllib

# Make the src layout visible to autodoc
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

# ---------------------------------------------------------------------------
# Project metadata
# ---------------------------------------------------------------------------
project = "engiNIR"
author = "engiNIR contributors"
copyright = "2026, engiNIR contributors"
_pyproject = tomllib.loads((PROJECT_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
release = str(_pyproject["project"]["version"])
version = release

# ---------------------------------------------------------------------------
# Extensions
# ---------------------------------------------------------------------------
extensions = [
    "sphinx.ext.autodoc",
    "sphinx.ext.autosummary",
    "sphinx.ext.napoleon",  # NumPy / Google docstring styles
    "sphinx.ext.viewcode",  # [source] links
    "sphinx.ext.intersphinx",  # cross-links to numpy / sklearn docs
    "myst_parser",  # Markdown support (.md files)
]

autosummary_generate = False

autodoc_default_options = {
    "members": True,
    "undoc-members": False,
    "show-inheritance": True,
    "special-members": "__init__",
}

autodoc_member_order = "bysource"

napoleon_numpy_docstring = True
napoleon_google_docstring = False
napoleon_use_param = False
napoleon_use_rtype = False
napoleon_use_ivar = True  # Attributes sections must not clash with documented dataclass fields

# Another project's docs site that does not answer is no fault of these docs, but
# under -W it failed the build (docs.scipy.org timed out in CI, 2026-11-23). Each
# inventory is tried twice, 30 s each; one still unreachable leaves its links out
# and is reported as info (see setup). Every other warning still fails the build.
intersphinx_timeout = 30


def _twice(url: str) -> tuple[str, tuple[None, None]]:
    return (url, (None, None))


intersphinx_mapping = {
    "python": _twice("https://docs.python.org/3"),
    "numpy": _twice("https://numpy.org/doc/stable"),
    "scipy": _twice("https://docs.scipy.org/doc/scipy"),
    "sklearn": _twice("https://scikit-learn.org/stable"),
    "pandas": _twice("https://pandas.pydata.org/docs"),
}

_UNREACHABLE = "failed to reach any of the inventories"


class _UnreachableInventoryIsInfo(logging.Filter):
    """Report an inventory that stayed unreachable as info, not as a warning."""

    def filter(self, record: logging.LogRecord) -> bool:
        if record.levelno == logging.WARNING and str(record.msg).startswith(_UNREACHABLE):
            record.levelno, record.levelname = logging.INFO, "INFO"
            record.msg = "built without these links: " + str(record.msg)
        return True


def setup(app):
    # Sphinx has no warning type for this message, so suppress_warnings cannot name it.
    from sphinx.ext.intersphinx._shared import LOGGER

    LOGGER.logger.addFilter(_UnreachableInventoryIsInfo())

# ---------------------------------------------------------------------------
# HTML output
# ---------------------------------------------------------------------------
html_theme = "sphinx_rtd_theme"
html_theme_options = {
    "navigation_depth": 4,
    "titles_only": False,
}
html_static_path = ["_static"]
html_logo = "_static/enginir_icon.png"
html_favicon = "_static/enginir_icon.png"

# ---------------------------------------------------------------------------
# Source
# ---------------------------------------------------------------------------
source_suffix = {
    ".rst": "restructuredtext",
    ".md": "markdown",
}
master_doc = "index"
exclude_patterns = [
    "_build",
    "Thumbs.db",
    ".DS_Store",
    "README.md",
    "examples/**",
]

suppress_warnings = ["app.add_directive", "ref.duplicate"]

# A reference to an engiNIR name that is not documented is a warning, so an error under -W.
# Not checked: names of other packages, private ones (``_module``, ``_Class``) and names given
# without their module.
nitpicky = True
nitpick_ignore_regex = [
    (r"py:.*", r"(?!enginir\.).*"),
    (r"py:.*", r"enginir\.(.*\.)?_.*"),
]
