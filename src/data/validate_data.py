"""
Validates the processed dataset before model training.
Raises ValueError for fatal issues; logs warnings for minor ones.
"""
from __future__ import annotations
import pandas as pd

from config.settings import (
    COL_TITLE, COL_DESCRIPTION, COL_CATEGORY,
    COL_COMBINED_TEXT, COL_CLEANED_TEXT, CATEGORIES
)
from src.utils.logger import get_logger

logger = get_logger(__name__)


def validate_processed(df: pd.DataFrame) -> bool:
    """
    Checks the processed DataFrame has all required columns,
    no null labels, and covers all 12 expected categories.
    Returns True if valid; raises ValueError otherwise.
    """
    errors = []

    required_cols = [COL_COMBINED_TEXT, COL_CLEANED_TEXT, COL_CATEGORY]
    for col in required_cols:
        if col not in df.columns:
            errors.append(f"Missing column: '{col}'")

    if COL_CATEGORY in df.columns:
        null_labels = df[COL_CATEGORY].isnull().sum()
        if null_labels > 0:
            errors.append(f"Null labels found: {null_labels}")

        found_cats = set(df[COL_CATEGORY].unique())
        expected_cats = set(CATEGORIES)
        missing = expected_cats - found_cats
        if missing:
            logger.warning("Missing categories in data: %s", missing)

    if errors:
        for e in errors:
            logger.error("Validation error: %s", e)
        raise ValueError(f"Dataset validation failed: {errors}")

    logger.info("Dataset validation passed — %d rows", len(df))
    return True
