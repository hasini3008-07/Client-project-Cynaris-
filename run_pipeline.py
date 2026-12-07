"""
Master pipeline runner — Week 1 + Week 2.

Usage:
    python run_pipeline.py           # full pipeline
    python run_pipeline.py --week1   # data prep only
    python run_pipeline.py --week2   # training only (needs processed CSV)
"""
from __future__ import annotations
import sys
import os
import argparse

# ── Make project root importable ─────────────────────────────────────────
ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)

from config.settings import (
    PRODUCTS_CSV, PROCESSED_CSV, DATA_PROCESSED_DIR,
    REPORTS_DIR, COL_CATEGORY, CATEGORIES,
)
from src.data.load_data import load_products, dataset_summary
from src.data.clean_data import clean_products
from src.data.validate_data import validate_processed
from src.preprocessing.text_preprocessor import preprocess_dataframe
from src.models.train_model import run_training
from src.models.evaluate_model import print_classification_report
from src.visualization.category_distribution import plot_category_distribution
from src.visualization.confusion_matrix import plot_confusion_matrix
from src.visualization.performance_charts import plot_model_comparison, plot_per_class_metrics
from src.utils.logger import get_logger

logger = get_logger("pipeline")


def run_week1():
    logger.info("╔══════════════════════════════════════╗")
    logger.info("║   WEEK 1 — DATA PREPARATION          ║")
    logger.info("╚══════════════════════════════════════╝")

    # 1. Load
    df = load_products(PRODUCTS_CSV)
    dataset_summary(df, name="Raw Products")

    # 2. Category distribution chart (raw)
    dist_path = plot_category_distribution(df, title="Raw Category Distribution")
    logger.info("Chart saved: %s", dist_path)

    # 3. Clean
    df_clean = clean_products(df)
    logger.info("After cleaning: %d rows", len(df_clean))

    # 4. Preprocess (NLP)
    df_processed = preprocess_dataframe(df_clean)

    # 5. Validate
    validate_processed(df_processed)

    # 6. Save
    os.makedirs(DATA_PROCESSED_DIR, exist_ok=True)
    df_processed.to_csv(PROCESSED_CSV, index=False)
    logger.info("Processed data saved → %s  (%d rows)", PROCESSED_CSV, len(df_processed))

    # 7. Category distribution (cleaned)
    from config.settings import REPORTS_DIR
    dist_clean = plot_category_distribution(
        df_processed,
        title="Cleaned Category Distribution",
        save_path=os.path.join(REPORTS_DIR, "charts", "category_distribution_clean.png"),
    )

    logger.info("Week 1 complete.")
    return df_processed


def run_week2():
    logger.info("╔══════════════════════════════════════╗")
    logger.info("║   WEEK 2 — MODEL TRAINING            ║")
    logger.info("╚══════════════════════════════════════╝")

    result = run_training(PROCESSED_CSV)

    # Print report
    print_classification_report(result["test_metrics"])

    version = result["version"]

    # Confusion matrix
    cm_path = plot_confusion_matrix(
        result["test_metrics"]["confusion_matrix"],
        labels=CATEGORIES,
        version=version,
    )

    # Model comparison chart
    comp_path = plot_model_comparison(result["comparison"], version=version)

    # Per-class chart
    per_class_path = plot_per_class_metrics(
        result["test_metrics"]["classification_report"],
        version=version,
    )

    logger.info("╔══════════════════════════════════════════╗")
    logger.info("║   WEEK 2 RESULTS SUMMARY                 ║")
    logger.info("╚══════════════════════════════════════════╝")
    logger.info("Best model       : %s", result["best_model"])
    logger.info("Val  accuracy    : %.4f", result["val_metrics"]["accuracy"])
    logger.info("Test accuracy    : %.4f", result["test_metrics"]["accuracy"])
    logger.info("Test F1-macro    : %.4f", result["test_metrics"]["f1_macro"])
    logger.info("Test F1-weighted : %.4f", result["test_metrics"]["f1_weighted"])
    logger.info("Model version    : %s", version)

    logger.info("Artifacts:")
    logger.info("  Confusion matrix  → %s", cm_path)
    logger.info("  Model comparison  → %s", comp_path)
    logger.info("  Per-class chart   → %s", per_class_path)

    logger.info("Week 2 complete.")
    return result


def main():
    parser = argparse.ArgumentParser(description="ShopSmart Retail ML Pipeline")
    parser.add_argument("--week1", action="store_true", help="Run data preparation only")
    parser.add_argument("--week2", action="store_true", help="Run model training only")
    args = parser.parse_args()

    if args.week1:
        run_week1()
    elif args.week2:
        run_week2()
    else:
        # Full pipeline
        run_week1()
        run_week2()


if __name__ == "__main__":
    main()
