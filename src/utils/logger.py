"""
Centralised logging configuration for ShopSmart Retail.
Call get_logger(__name__) in every module.
"""
import logging
import os
import sys
from datetime import datetime

# Lazy import to avoid circular dependency
def _get_settings():
    try:
        import sys, os
        sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))
        from config.settings import LOGS_DIR, LOG_LEVEL, LOG_FORMAT, LOG_DATE_FORMAT
        return LOGS_DIR, LOG_LEVEL, LOG_FORMAT, LOG_DATE_FORMAT
    except Exception:
        return None, "INFO", "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s", "%Y-%m-%d %H:%M:%S"


def get_logger(name: str) -> logging.Logger:
    """Return a named logger that writes to console + a rotating log file."""
    logger = logging.getLogger(name)

    if logger.handlers:          # Already configured
        return logger

    logs_dir, level_str, fmt, datefmt = _get_settings()

    level = getattr(logging, level_str.upper(), logging.INFO)
    logger.setLevel(level)

    formatter = logging.Formatter(fmt, datefmt=datefmt)

    # Console handler
    ch = logging.StreamHandler(sys.stdout)
    ch.setLevel(level)
    ch.setFormatter(formatter)
    logger.addHandler(ch)

    # File handler (optional — only if logs dir exists / can be created)
    if logs_dir:
        try:
            os.makedirs(logs_dir, exist_ok=True)
            log_file = os.path.join(
                logs_dir,
                f"shopsmart_{datetime.now().strftime('%Y%m%d')}.log"
            )
            fh = logging.FileHandler(log_file, encoding="utf-8")
            fh.setLevel(level)
            fh.setFormatter(formatter)
            logger.addHandler(fh)
        except Exception:
            pass  # File logging is best-effort

    logger.propagate = False
    return logger
