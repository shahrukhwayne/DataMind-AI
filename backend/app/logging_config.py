"""Logging setup. One call at start-up configures the whole app."""

import logging
import sys

LOG_FORMAT = "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"


def setup_logging(level: str = "INFO") -> None:
    root = logging.getLogger()
    root.setLevel(level.upper())
    # Replace our own handler on re-configuration; leave foreign handlers (pytest) alone.
    for handler in list(root.handlers):
        if getattr(handler, "_datamind", False):
            root.removeHandler(handler)
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(logging.Formatter(LOG_FORMAT))
    handler._datamind = True  # type: ignore[attr-defined]
    root.addHandler(handler)
    # Keep third-party chatter down.
    logging.getLogger("sqlalchemy.engine").setLevel(logging.WARNING)
    logging.getLogger("multipart").setLevel(logging.WARNING)
