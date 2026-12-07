"""
Data cleaning pipeline for products CSV.
Removes duplicates, missing values, validates categories.
"""
from __future__ import annotations
import pandas as pd

from config.settings import (
    COL_PRODUCT_ID, COL_TITLE, COL_DESCRIPTION, COL_CATEGORY,
    CATEGORIES
)
from src.utils.logger import get_logger

logger = get_logger(__name__)


def clean_products(df: pd.DataFrame) -> pd.DataFrame:
    """
    Clean the products dataset:
    - Drop duplicates
    - Drop rows with null title or description or category
    - Filter to known 12 categories
    - Strip whitespace
    """
    logger.info("Starting data cleaning — input shape: %s", df.shape)
    df = df.copy()
    n_start = len(df)

    # 1. Drop duplicates
    df.drop_duplicates(inplace=True)
    n_dups = n_start - len(df)
    if n_dups > 0:
        logger.info("  Dropped %d duplicate rows", n_dups)

    # 2. Drop rows missing critical fields
    required = [COL_PRODUCT_ID, COL_TITLE, COL_DESCRIPTION, COL_CATEGORY]
    df.dropna(subset=required, inplace=True)
    n_na = n_start - n_dups - len(df)
    if n_na > 0:
        logger.info("  Dropped %d rows with missing critical fields", n_na)

    # 3. Strip whitespace
    for col in [COL_TITLE, COL_DESCRIPTION, COL_CATEGORY]:
        df[col] = df[col].astype(str).str.strip()

    # 4. Filter to known categories
    df = df[df[COL_CATEGORY].isin(CATEGORIES)].copy()
    n_invalid_cat = n_start - n_dups - n_na - len(df)
    if n_invalid_cat > 0:
        logger.info("  Dropped %d rows with unknown categories", n_invalid_cat)

    logger.info("Cleaning complete — output shape: %s", df.shape)
    return df.reset_index(drop=True)
