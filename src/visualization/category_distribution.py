"""
Category distribution chart.
"""
from __future__ import annotations
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from config.settings import REPORTS_DIR, COL_CATEGORY
from src.utils.logger import get_logger

logger = get_logger(__name__)

PALETTE = [
    "#2196F3", "#4CAF50", "#FF9800", "#9C27B0", "#F44336",
    "#00BCD4", "#FF5722", "#795548", "#607D8B", "#E91E63",
    "#8BC34A", "#FFC107",
]


def plot_category_distribution(
    df: pd.DataFrame,
    title: str = "Product Category Distribution",
    save_path: str | None = None,
) -> str:
    """
    Horizontal bar chart of category counts.
    """
    counts = df[COL_CATEGORY].value_counts().sort_values(ascending=True)

    fig, ax = plt.subplots(figsize=(10, 7))
    bars = ax.barh(
        counts.index, counts.values,
        color=PALETTE[:len(counts)], edgecolor="white", height=0.7,
    )
    ax.bar_label(bars, padding=4, fontsize=10, fontweight="bold")
    ax.set_xlabel("Number of Products", fontsize=11)
    ax.set_title(title, fontsize=13, fontweight="bold", pad=12)
    ax.set_xlim(0, counts.max() * 1.15)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="x", linestyle="--", alpha=0.4)
    plt.tight_layout()

    if save_path is None:
        out_dir = os.path.join(REPORTS_DIR, "charts")
        os.makedirs(out_dir, exist_ok=True)
        save_path = os.path.join(out_dir, "category_distribution.png")

    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    logger.info("Category distribution chart saved → %s", save_path)
    plt.close(fig)
    return save_path
