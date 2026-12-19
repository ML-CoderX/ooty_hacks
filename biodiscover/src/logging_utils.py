"""Consistent console logging for scripts and pipeline stages."""

import logging


def configure_logging(level: int = logging.INFO) -> None:
    """Configure the default console format once."""
    logging.basicConfig(level=level, format="%(levelname)s %(name)s %(message)s")


def get_logger(name: str) -> logging.Logger:
    """Return a module-scoped logger without installing duplicate handlers."""
    return logging.getLogger(name)
