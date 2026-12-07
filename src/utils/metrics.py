"""
Metric helpers used across the pipeline.
"""
from __future__ import annotations
import json
import os
from datetime import datetime
from typing import Any, Dict, List

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

from src.utils.logger import get_logger

logger = get_logger(__name__)


def compute_metrics(
    y_true: List[Any],
    y_pred: List[Any],
    labels: List[str] | None = None,
) -> Dict[str, Any]:
    """
    Compute a full set of classification metrics.

    Returns a dict with:
        accuracy, precision_macro, recall_macro,
        f1_macro, f1_weighted, classification_report (dict),
        confusion_matrix (list-of-lists)
    """
    report_dict = classification_report(
        y_true, y_pred,
        labels=labels,
        output_dict=True,
        zero_division=0,
    )

    metrics = {
        "accuracy":          round(float(accuracy_score(y_true, y_pred)), 4),
        "precision_macro":   round(float(precision_score(y_true, y_pred, average="macro",   zero_division=0)), 4),
        "recall_macro":      round(float(recall_score(y_true, y_pred,    average="macro",   zero_division=0)), 4),
        "f1_macro":          round(float(f1_score(y_true, y_pred,        average="macro",   zero_division=0)), 4),
        "f1_weighted":       round(float(f1_score(y_true, y_pred,        average="weighted",zero_division=0)), 4),
        "classification_report": report_dict,
        "confusion_matrix":  confusion_matrix(y_true, y_pred, labels=labels).tolist(),
        "computed_at":       datetime.now().isoformat(),
    }

    logger.info(
        "Metrics — Acc: %.4f | P-macro: %.4f | R-macro: %.4f | "
        "F1-macro: %.4f | F1-weighted: %.4f",
        metrics["accuracy"],
        metrics["precision_macro"],
        metrics["recall_macro"],
        metrics["f1_macro"],
        metrics["f1_weighted"],
    )
    return metrics


def save_metrics(metrics: Dict[str, Any], filepath: str) -> None:
    """Serialise metrics dict to JSON."""
    os.makedirs(os.path.dirname(filepath), exist_ok=True)

    # numpy types → native Python
    def _default(obj):
        if isinstance(obj, (np.integer,)):  return int(obj)
        if isinstance(obj, (np.floating,)): return float(obj)
        if isinstance(obj, np.ndarray):     return obj.tolist()
        raise TypeError(f"Not serialisable: {type(obj)}")

    with open(filepath, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2, default=_default)

    logger.info("Metrics saved → %s", filepath)


def load_metrics(filepath: str) -> Dict[str, Any]:
    with open(filepath, "r", encoding="utf-8") as f:
        return json.load(f)
