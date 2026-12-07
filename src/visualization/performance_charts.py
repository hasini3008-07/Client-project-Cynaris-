"""
Model comparison and per-class performance charts.
"""
from __future__ import annotations
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from config.settings import REPORTS_DIR
from src.utils.logger import get_logger

logger = get_logger(__name__)


def plot_model_comparison(
    comparison: dict,
    version: str = "v1",
) -> str:
    """
    Bar chart comparing val_accuracy, val_f1_macro, val_f1_weighted
    across all trained models.
    """
    models  = list(comparison.keys())
    metrics = ["val_accuracy", "val_f1_macro", "val_f1_weighted"]
    labels  = ["Val Accuracy", "Val F1-Macro", "Val F1-Weighted"]
    colors  = ["#2196F3", "#4CAF50", "#FF9800"]

    x     = np.arange(len(models))
    width = 0.25

    fig, ax = plt.subplots(figsize=(11, 6))

    for i, (metric, label, color) in enumerate(zip(metrics, labels, colors)):
        values = [comparison[m].get(metric, 0) for m in models]
        rects  = ax.bar(x + i * width, values, width, label=label, color=color, edgecolor="white")
        ax.bar_label(rects, fmt="%.3f", padding=2, fontsize=8.5)

    ax.set_xlabel("Model", fontsize=11)
    ax.set_ylabel("Score", fontsize=11)
    ax.set_title(f"Model Comparison — Validation Set  ({version})", fontsize=13, fontweight="bold")
    ax.set_xticks(x + width)
    ax.set_xticklabels([m.replace("_", " ").title() for m in models])
    ax.set_ylim(0, 1.08)
    ax.legend(fontsize=9)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    plt.tight_layout()

    out_dir = os.path.join(REPORTS_DIR, "charts")
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, f"model_comparison_{version}.png")
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    logger.info("Model comparison chart saved → %s", out_path)
    plt.close(fig)
    return out_path


def plot_per_class_metrics(
    report: dict,
    version: str = "v1",
) -> str:
    """
    Grouped bar chart of precision, recall, F1 per category.
    """
    skip_keys = {"accuracy", "macro avg", "weighted avg"}
    categories = [k for k in report if k not in skip_keys and isinstance(report[k], dict)]
    categories_sorted = sorted(categories)

    precisions = [report[c]["precision"] for c in categories_sorted]
    recalls    = [report[c]["recall"]    for c in categories_sorted]
    f1s        = [report[c]["f1-score"]  for c in categories_sorted]

    x     = np.arange(len(categories_sorted))
    width = 0.26

    fig, ax = plt.subplots(figsize=(16, 7))
    ax.bar(x - width, precisions, width, label="Precision", color="#2196F3", edgecolor="white")
    ax.bar(x,         recalls,    width, label="Recall",    color="#4CAF50", edgecolor="white")
    ax.bar(x + width, f1s,        width, label="F1-Score",  color="#FF9800", edgecolor="white")

    ax.set_xlabel("Category", fontsize=11)
    ax.set_ylabel("Score", fontsize=11)
    ax.set_title(f"Per-Category Performance — Test Set  ({version})", fontsize=13, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(categories_sorted, rotation=35, ha="right", fontsize=9)
    ax.set_ylim(0, 1.1)
    ax.legend(fontsize=9)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    plt.tight_layout()

    out_dir = os.path.join(REPORTS_DIR, "charts")
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, f"per_class_metrics_{version}.png")
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    logger.info("Per-class metrics chart saved → %s", out_path)
    plt.close(fig)
    return out_path
