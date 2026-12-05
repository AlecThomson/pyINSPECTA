"""Logging module for sdhdf

Messages at INFO and above are printed by default. If the application has
configured logging itself (e.g. with ``logging.basicConfig``), messages go
through that configuration instead, so nothing is printed twice. Use
:func:`set_verbosity` to change the level.
"""

from __future__ import annotations

import logging
import sys


# StreamHandler can't be subscripted at runtime on Python 3.10
class _DefaultHandler(logging.StreamHandler):  # type: ignore[type-arg]
    """Print messages unless the root logger has handlers of its own."""

    def __init__(self) -> None:
        super().__init__()
        self.setFormatter(logging.Formatter("%(name)s - %(levelname)s: %(message)s"))

    def emit(self, record: logging.LogRecord) -> None:
        if not logging.getLogger().handlers:
            self.stream = sys.stderr  # stderr may be replaced (e.g. by Jupyter)
            super().emit(record)


logger = logging.getLogger("sdhdf")
logger.setLevel(logging.INFO)
logger.addHandler(_DefaultHandler())


def set_verbosity(level: int | str = logging.INFO) -> None:
    """Set the level of sdhdf log messages, e.g. ``"DEBUG"`` or ``"WARNING"``.

    Args:
        level (int | str, optional): Logging level. Defaults to INFO.
    """
    logger.setLevel(level)
