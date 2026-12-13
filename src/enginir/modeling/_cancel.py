"""Canceling a fit between its folds (viewer-workspace-ui contract, Window lifetime).

:func:`~enginir.modeling.fit_model_run` takes a plain ``cancel`` callable and
polls it between its steps. Inside a step the folds of the cross-validation
run in estimators that scikit-learn clones (a callable holding a lock cannot
be copied), so the fit makes its ``cancel`` visible to the fold loops of its
own thread with :func:`cancellable`, and each fold asks :func:`stop_if_cancelled`.
"""

from __future__ import annotations

import threading
from collections.abc import Callable, Iterator
from contextlib import contextmanager

from .._logging import get_logger

logger = get_logger(__name__)

_LOCAL = threading.local()


class FitCancelledError(RuntimeError):
    """A fit stopped because its ``cancel`` callable returned ``True``."""


@contextmanager
def cancellable(cancel: Callable[[], bool] | None) -> Iterator[None]:
    """Let the fold loops of this thread stop when ``cancel()`` returns ``True``."""
    previous = getattr(_LOCAL, "cancel", None)
    _LOCAL.cancel = cancel
    try:
        yield
    finally:
        _LOCAL.cancel = previous


def stop_if_cancelled(during: str) -> None:
    """Raise :class:`FitCancelledError` when the fit of this thread is canceled."""
    cancel = getattr(_LOCAL, "cancel", None)
    if cancel is not None and cancel():
        logger.info("Fit canceled during {}", during)
        raise FitCancelledError(f"The fit was canceled during {during}")
