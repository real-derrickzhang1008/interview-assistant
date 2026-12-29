"""Application logger configuration."""

import logging
from logging.handlers import RotatingFileHandler
import sys

from config.settings import get_settings_dir


def setup_logger(name: str = "interview-assistant") -> logging.Logger:
    """Configure and return application logger.

    Configures the root logger so ALL modules' debug output
    (core.llm.*, ui.*, etc.) is captured in a size-bounded rotating log file.
    """
    root = logging.getLogger()

    # Only setup once
    if root.handlers:
        return logging.getLogger(name)

    root.setLevel(logging.DEBUG)

    log_dir = get_settings_dir()
    log_file = log_dir / "app.log"

    # Rotating file handler (max 5 MB x 3 backups) so logs never grow unbounded
    file_handler = RotatingFileHandler(
        log_file, maxBytes=5 * 1024 * 1024, backupCount=3, encoding="utf-8"
    )
    file_handler.setLevel(logging.DEBUG)
    file_fmt = logging.Formatter(
        "%(asctime)s [%(levelname)s] %(name)s:%(lineno)d - %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    file_handler.setFormatter(file_fmt)

    # Console handler - INFO and above only
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(logging.INFO)
    console_fmt = logging.Formatter("%(levelname)s: %(message)s")
    console_handler.setFormatter(console_fmt)

    root.addHandler(file_handler)
    root.addHandler(console_handler)

    return logging.getLogger(name)
