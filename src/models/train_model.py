"""
Training pipeline.
Splits data → fits TF-IDF → trains models → selects best on validation.
"""
from __future__ import annotations
import os
import json
from datetime import datetime
from typing import Dict, Tuple, Any

import pandas as pd
import numpy as np
import joblib
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC
from sklearn.model_selection import StratifiedShuffleSplit

from config.settings import (
    PROCESSED_CSV, MODELS_DIR, MODEL_METADATA_DIR,
    COL_CLEANED_TEXT, COL_CATEGORY, CATEGORIES,
    TEST_SIZE, VALIDATION_SIZE, RANDOM_STATE,
    NB_ALPHA, LR_C, LR_MAX_ITER, LR_SOLVER, SVM_C, SVM_MAX_ITER,
    MIN_ACCURACY,
    DATA_VALIDATION_DIR,
)
from src.features.tfidf_features import fit_transform_vectorizer, transform_texts
from src.models.evaluate_model import evaluate_model
from src.utils.logger import get_logger

logger = get_logger(__name__)


# ── Split ─────────────────────────────────────────────────────────────────

def stratified_split(
    df: pd.DataFrame,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Split into train / val / test using stratified sampling.
    test_size=0.15, val_size=0.15 of remaining → ~70/15/15 split.
    """
    texts = df[COL_CLEANED_TEXT]
    labels = df[COL_CATEGORY]

    # First, carve off the test set
    sss_test = StratifiedShuffleSplit(n_splits=1, test_size=TEST_SIZE, random_state=RANDOM_STATE)
    for train_val_idx, test_idx in sss_test.split(texts, labels):
        df_train_val = df.iloc[train_val_idx].copy()
        df_test      = df.iloc[test_idx].copy()

    # Then, carve validation from the remaining train_val
    val_fraction = VALIDATION_SIZE / (1 - TEST_SIZE)
    sss_val = StratifiedShuffleSplit(n_splits=1, test_size=val_fraction, random_state=RANDOM_STATE)
    tv_texts = df_train_val[COL_CLEANED_TEXT]
    tv_labels = df_train_val[COL_CATEGORY]
    for train_idx, val_idx in sss_val.split(tv_texts, tv_labels):
        df_train = df_train_val.iloc[train_idx].copy()
        df_val   = df_train_val.iloc[val_idx].copy()

    logger.info(
        "Split — Train: %d | Val: %d | Test: %d",
        len(df_train), len(df_val), len(df_test),
    )
    return df_train, df_val, df_test


# ── Model factory ─────────────────────────────────────────────────────────

def _make_models() -> Dict[str, Any]:
    return {
        "naive_bayes": MultinomialNB(alpha=NB_ALPHA),
        "logistic_regression": LogisticRegression(
            C=LR_C, max_iter=LR_MAX_ITER, solver=LR_SOLVER,
            random_state=RANDOM_STATE,
        ),
        "linear_svm": LinearSVC(
            C=SVM_C, max_iter=SVM_MAX_ITER, random_state=RANDOM_STATE,
        ),
    }


# ── Main training entry-point ─────────────────────────────────────────────

def run_training(processed_csv: str = PROCESSED_CSV, version: str | None = None) -> Dict[str, Any]:
    """
    Full training run:
    1. Load processed data
    2. Split
    3. Fit TF-IDF on train only
    4. Train all models
    5. Select best on validation accuracy
    6. Evaluate winner on untouched test set
    7. Save artifacts
    """
    if not os.path.exists(processed_csv):
        raise FileNotFoundError(f"Processed CSV not found: {processed_csv}")

    # Auto-increment version
    if version is None:
        version = _next_version()
    logger.info("Starting training — version: %s", version)

    df = pd.read_csv(processed_csv)
    logger.info("Loaded processed data: %d rows", len(df))

    df_train, df_val, df_test = stratified_split(df)

    # Save splits for reproducibility
    os.makedirs(DATA_VALIDATION_DIR, exist_ok=True)
    df_train.to_csv(os.path.join(DATA_VALIDATION_DIR, "train_split.csv"), index=False)
    df_val.to_csv(  os.path.join(DATA_VALIDATION_DIR, "val_split.csv"),   index=False)
    df_test.to_csv( os.path.join(DATA_VALIDATION_DIR, "test_split.csv"),  index=False)

    # Fit TF-IDF on training text ONLY
    vec, X_train = fit_transform_vectorizer(df_train[COL_CLEANED_TEXT], version=version)
    X_val  = transform_texts(vec, df_val[COL_CLEANED_TEXT])
    X_test = transform_texts(vec, df_test[COL_CLEANED_TEXT])

    y_train = df_train[COL_CATEGORY].values
    y_val   = df_val[COL_CATEGORY].values
    y_test  = df_test[COL_CATEGORY].values

    # ── Train and compare on validation set ─────────────────────────────
    model_zoo = _make_models()
    comparison: Dict[str, Dict] = {}

    for name, clf in model_zoo.items():
        logger.info("Training %s …", name)
        clf.fit(X_train, y_train)
        metrics = evaluate_model(clf, X_val, y_val, split="validation", labels=CATEGORIES)
        comparison[name] = {"model": clf, "val_metrics": metrics}
        logger.info("  %s  val_accuracy=%.4f", name, metrics["accuracy"])

    # ── Select best model (validation accuracy) ──────────────────────────
    best_name = max(comparison, key=lambda n: comparison[n]["val_metrics"]["accuracy"])
    best_clf  = comparison[best_name]["model"]
    best_val  = comparison[best_name]["val_metrics"]

    logger.info("Best model on validation: %s (acc=%.4f)", best_name, best_val["accuracy"])

    # ── Evaluate on untouched test set ───────────────────────────────────
    test_metrics = evaluate_model(best_clf, X_test, y_test, split="test", labels=CATEGORIES)
    logger.info("Test accuracy: %.4f", test_metrics["accuracy"])

    if test_metrics["accuracy"] < MIN_ACCURACY:
        logger.warning(
            "Test accuracy %.4f is below target %.2f — "
            "consider tuning hyperparameters or preprocessing.",
            test_metrics["accuracy"], MIN_ACCURACY,
        )

    # ── Build comparison summary ─────────────────────────────────────────
    comparison_summary = {
        name: {
            "val_accuracy":   info["val_metrics"]["accuracy"],
            "val_f1_macro":   info["val_metrics"]["f1_macro"],
            "val_f1_weighted":info["val_metrics"]["f1_weighted"],
        }
        for name, info in comparison.items()
    }

    # ── Save artifacts ───────────────────────────────────────────────────
    _save_artifacts(
        version=version,
        model=best_clf,
        model_name=best_name,
        vectorizer=vec,
        val_metrics=best_val,
        test_metrics=test_metrics,
        comparison=comparison_summary,
        train_size=len(df_train),
        val_size=len(df_val),
        test_size=len(df_test),
    )

    result = {
        "version":          version,
        "best_model":       best_name,
        "val_metrics":      best_val,
        "test_metrics":     test_metrics,
        "comparison":       comparison_summary,
        "train_size":       len(df_train),
        "val_size":         len(df_val),
        "test_size":        len(df_test),
    }
    return result


# ── Helpers ──────────────────────────────────────────────────────────────

def _next_version() -> str:
    """Auto-increment: v1, v2, …"""
    existing = []
    if os.path.exists(MODELS_DIR):
        for entry in os.listdir(MODELS_DIR):
            if entry.startswith("v") and entry != "latest":
                try:
                    existing.append(int(entry[1:]))
                except ValueError:
                    pass
    nxt = max(existing, default=0) + 1
    return f"v{nxt}"


def _save_artifacts(
    version: str,
    model: Any,
    model_name: str,
    vectorizer: Any,
    val_metrics: Dict,
    test_metrics: Dict,
    comparison: Dict,
    train_size: int,
    val_size: int,
    test_size: int,
) -> None:
    version_dir = os.path.join(MODELS_DIR, version)
    latest_dir  = os.path.join(MODELS_DIR, "latest")
    os.makedirs(version_dir, exist_ok=True)
    os.makedirs(latest_dir,  exist_ok=True)
    os.makedirs(MODEL_METADATA_DIR, exist_ok=True)

    # Model
    model_path = os.path.join(version_dir, f"model_{version}.joblib")
    joblib.dump(model, model_path)

    # Vectorizer copy inside version dir
    vec_path = os.path.join(version_dir, f"tfidf_{version}.joblib")
    joblib.dump(vectorizer, vec_path)

    # Latest symlinks / copies
    joblib.dump(model,       os.path.join(latest_dir, "model_latest.joblib"))
    joblib.dump(vectorizer,  os.path.join(latest_dir, "tfidf_latest.joblib"))

    # Metadata JSON
    metadata = {
        "version":           version,
        "model_name":        model_name,
        "training_date":     datetime.now().isoformat(),
        "train_size":        train_size,
        "val_size":          val_size,
        "test_size":         test_size,
        "total_records":     train_size + val_size + test_size,
        "categories":        CATEGORIES,
        "val_metrics":       val_metrics,
        "test_metrics":      test_metrics,
        "model_comparison":  comparison,
        "tfidf_config": {
            "max_features":  20000,
            "ngram_range":   [1, 2],
            "min_df":        2,
            "max_df":        0.95,
            "sublinear_tf":  True,
        },
    }

    def _default(obj):
        if isinstance(obj, (int,)):    return int(obj)
        if isinstance(obj, (float,)):  return float(obj)
        import numpy as np
        if isinstance(obj, np.integer):  return int(obj)
        if isinstance(obj, np.floating): return float(obj)
        if isinstance(obj, np.ndarray):  return obj.tolist()
        return str(obj)

    meta_path = os.path.join(MODEL_METADATA_DIR, f"metadata_{version}.json")
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2, default=_default)
    # Also write as latest
    with open(os.path.join(MODEL_METADATA_DIR, "metadata_latest.json"), "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2, default=_default)

    logger.info("Artifacts saved:")
    logger.info("  Model      → %s", model_path)
    logger.info("  Vectorizer → %s", vec_path)
    logger.info("  Metadata   → %s", meta_path)
