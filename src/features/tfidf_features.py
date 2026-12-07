"""
TF-IDF vectorizer builder.
Fits on training data only — never on val/test to prevent data leakage.
"""
from __future__ import annotations
import os
import joblib
from typing import Tuple

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from sklearn.feature_extraction.text import TfidfVectorizer

from config.settings import (
    TFIDF_MAX_FEATURES, TFIDF_NGRAM_RANGE,
    TFIDF_MIN_DF, TFIDF_MAX_DF, TFIDF_SUBLINEAR_TF,
    COL_CLEANED_TEXT, VECTORIZERS_DIR,
)
from src.utils.logger import get_logger

logger = get_logger(__name__)


def build_vectorizer() -> TfidfVectorizer:
    return TfidfVectorizer(
        max_features=TFIDF_MAX_FEATURES,
        ngram_range=TFIDF_NGRAM_RANGE,
        min_df=TFIDF_MIN_DF,
        max_df=TFIDF_MAX_DF,
        sublinear_tf=TFIDF_SUBLINEAR_TF,
        strip_accents="unicode",
        analyzer="word",
    )


def fit_transform_vectorizer(
    train_texts: pd.Series,
    version: str = "v1",
) -> Tuple[TfidfVectorizer, csr_matrix]:
    """
    Fit TF-IDF on training texts.
    Returns the fitted vectorizer and the training feature matrix.
    """
    logger.info("Fitting TF-IDF on %d training samples …", len(train_texts))
    vec = build_vectorizer()
    X_train = vec.fit_transform(train_texts)
    logger.info(
        "TF-IDF fitted — vocabulary size: %d, feature matrix: %s",
        len(vec.vocabulary_), X_train.shape,
    )

    # Save vectorizer
    os.makedirs(VECTORIZERS_DIR, exist_ok=True)
    vec_path = os.path.join(VECTORIZERS_DIR, f"tfidf_{version}.joblib")
    joblib.dump(vec, vec_path)
    logger.info("Vectorizer saved → %s", vec_path)

    return vec, X_train


def transform_texts(
    vectorizer: TfidfVectorizer,
    texts: pd.Series,
) -> csr_matrix:
    """Transform new texts using an already-fitted vectorizer."""
    return vectorizer.transform(texts)


def load_vectorizer(version: str = "v1") -> TfidfVectorizer:
    vec_path = os.path.join(VECTORIZERS_DIR, f"tfidf_{version}.joblib")
    if not os.path.exists(vec_path):
        raise FileNotFoundError(f"Vectorizer not found: {vec_path}")
    vec = joblib.load(vec_path)
    logger.info("Vectorizer loaded from %s", vec_path)
    return vec
