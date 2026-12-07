"""
Confusion matrix heatmap generator.
"""
from __future__ import annotations
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")          # non-interactive backend for server use
import matplotlib.pyplot as plt
import seaborn as sns

from config.settings import REPORTS_DIR, CATEGORIES
from src.utils.logger import get_logger

logger = get_logger(__name__)


def plot_confusion_matrix(
    cm: list,                       # list-of-lists from metrics dict
    labels: list = CATEGORIES,
    version: str = "v1",
    save: bool = True,
) -> str:
    """
    Plot and optionally save a confusion matrix heatmap.
    Returns the file path.
    """
    cm_array = np.array(cm)
    # Normalise per row (true label) → recall perspective
    with np.errstate(divide="ignore", invalid="ignore"):
        cm_norm = cm_array.astype(float) / cm_array.sum(axis=1, keepdims=True)
        cm_norm = np.nan_to_num(cm_norm)

    fig, axes = plt.subplots(1, 2, figsize=(22, 9))
    fig.suptitle(f"Confusion Matrix — ShopSmart Retail  ({version})", fontsize=14, fontweight="bold")

    # Raw counts
    sns.heatmap(
        cm_array, annot=True, fmt="d", cmap="Blues",
        xticklabels=labels, yticklabels=labels,
        ax=axes[0], linewidths=0.5, linecolor="gray",
    )
    axes[0].set_title("Raw Counts")
    axes[0].set_xlabel("Predicted Category")
    axes[0].set_ylabel("True Category")
    axes[0].tick_params(axis="x", rotation=45)
    axes[0].tick_params(axis="y", rotation=0)

    # Normalised
    sns.heatmap(
        cm_norm, annot=True, fmt=".2f", cmap="YlOrRd",
        xticklabels=labels, yticklabels=labels,
        ax=axes[1], linewidths=0.5, linecolor="gray",
        vmin=0, vmax=1,
    )
    axes[1].set_title("Normalised (Row-wise Recall)")
    axes[1].set_xlabel("Predicted Category")
    axes[1].set_ylabel("True Category")
    axes[1].tick_params(axis="x", rotation=45)
    axes[1].tick_params(axis="y", rotation=0)

    plt.tight_layout(rect=[0, 0, 1, 0.96])

    out_dir = os.path.join(REPORTS_DIR, "confusion_matrix")
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, f"confusion_matrix_{version}.png")

    if save:
        plt.savefig(out_path, dpi=150, bbox_inches="tight")
        logger.info("Confusion matrix saved → %s", out_path)

    plt.close(fig)
    return out_path
