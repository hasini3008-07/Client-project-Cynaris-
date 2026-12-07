"""
Evaluation helpers. Called with any fitted sklearn classifier.
"""
from __future__ import annotations
import os
from typing import Any, Dict, List

import numpy as np
from scipy.sparse import csr_matrix

from src.utils.metrics import compute_metrics, save_metrics
from config.settings import REPORTS_DIR
from src.utils.logger import get_logger

logger = get_logger(__name__)


def evaluate_model(
    model: Any,
    X: csr_matrix,
    y_true: np.ndarray,
    split: str = "test",
    labels: List[str] | None = None,
    save: bool = True,
) -> Dict[str, Any]:
    """
    Predict and compute all metrics for a given split.
    Optionally saves JSON to reports/model_evaluation/.
    """
    y_pred = model.predict(X)
    metrics = compute_metrics(y_true, y_pred, labels=labels)
    metrics["split"] = split

    if save:
        from datetime import datetime
        fname = f"metrics_{split}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
        out_path = os.path.join(REPORTS_DIR, "model_evaluation", fname)
        save_metrics(metrics, out_path)

    return metrics


def print_classification_report(metrics: Dict[str, Any]) -> None:
    """Pretty-print classification report from metrics dict."""
    report = metrics.get("classification_report", {})
    split  = metrics.get("split", "unknown")

    print(f"\n{'='*60}")
    print(f"  CLASSIFICATION REPORT  ({split.upper()})")
    print(f"{'='*60}")
    print(f"{'Category':<30} {'Precision':>10} {'Recall':>10} {'F1':>10} {'Support':>10}")
    print(f"{'─'*60}")

    for label, stats in sorted(report.items()):
        if label in ("accuracy", "macro avg", "weighted avg"):
            continue
        if isinstance(stats, dict):
            print(f"{label:<30} {stats['precision']:>10.4f} {stats['recall']:>10.4f} "
                  f"{stats['f1-score']:>10.4f} {int(stats['support']):>10}")

    print(f"{'─'*60}")
    for agg in ("macro avg", "weighted avg"):
        if agg in report and isinstance(report[agg], dict):
            s = report[agg]
            print(f"{agg:<30} {s['precision']:>10.4f} {s['recall']:>10.4f} "
                  f"{s['f1-score']:>10.4f} {int(s['support']):>10}")

    print(f"\n  Accuracy : {metrics['accuracy']:.4f}")
    print(f"  F1-macro : {metrics['f1_macro']:.4f}")
    print(f"  F1-weight: {metrics['f1_weighted']:.4f}")
    print(f"{'='*60}\n")
