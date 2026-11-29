"""Choices of the preprocessing steps, importable without SciPy or scikit-learn (the
project layer validates stored recipes with them)."""

#: Edge handling of :class:`~enginir.preprocessing.SavitzkyGolay`.
SG_EDGES = ("interp", "drop")
