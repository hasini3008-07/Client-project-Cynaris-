"""
Loads raw datasets. Never modifies originals.
"""
from __future__ import annotations
import json
import os

import pandas as pd

from config.settings import PRODUCTS_CSV, REVIEWS_CSV, TESTS_JSON
from src.utils.logger import get_logger

logger = get_logger(__name__)


def load_products(path: str = PRODUCTS_CSV) -> pd.DataFrame:
    """Load aiml_shopmart_products.csv and return as DataFrame."""
    if not os.path.exists(path):
        raise FileNotFoundError(f"Products CSV not found: {path}")
    df = pd.read_csv(path)
    logger.info("Loaded products: %d rows × %d cols from %s", *df.shape, path)
    return df


def load_reviews(path: str = REVIEWS_CSV) -> pd.DataFrame:
    """Load aiml_product_reviews.csv (may be named .xls but is CSV)."""
    if not os.path.exists(path):
        raise FileNotFoundError(f"Reviews file not found: {path}")
    try:
        df = pd.read_csv(path)
    except Exception:
        df = pd.read_excel(path)
    logger.info("Loaded reviews: %d rows × %d cols from %s", *df.shape, path)
    return df


def load_tests(path: str = TESTS_JSON) -> list:
    """Load aiml_ecommerce_tests.json (purchase-prediction test cases)."""
    if not os.path.exists(path):
        raise FileNotFoundError(f"Tests JSON not found: {path}")
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    logger.info("Loaded %d test records from %s", len(data), path)
    return data


def dataset_summary(df: pd.DataFrame, name: str = "Dataset") -> None:
    """Print a quick summary to the logger."""
    logger.info("─── %s Summary ───", name)
    logger.info("Shape      : %d rows × %d columns", *df.shape)
    logger.info("Columns    : %s", list(df.columns))
    logger.info("Dtypes     :\n%s", df.dtypes.to_string())
    logger.info("Null counts:\n%s", df.isnull().sum().to_string())
    logger.info("Duplicates : %d", df.duplicated().sum())
