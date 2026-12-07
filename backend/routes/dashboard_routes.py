"""Dashboard API routes — aggregate stats for the UI."""
from flask import Blueprint, jsonify
import sys, os, json

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)

from backend.services.model_service import get_model_metadata, list_model_versions
from backend.services.prediction_service import load_history
from config.settings import PROCESSED_CSV, CATEGORIES

dashboard_bp = Blueprint("dashboard", __name__)


@dashboard_bp.route("/stats", methods=["GET"])
def stats():
    meta     = get_model_metadata("latest")
    history  = load_history()
    versions = list_model_versions()

    # Dataset size
    total_records = 0
    try:
        import pandas as pd
        if os.path.exists(PROCESSED_CSV):
            df = pd.read_csv(PROCESSED_CSV)
            total_records = len(df)
    except Exception:
        pass

    result = {
        "total_training_records": total_records,
        "num_categories":         len(CATEGORIES),
        "categories":             CATEGORIES,
        "current_version":        meta.get("version") if meta else None,
        "model_name":             meta.get("model_name") if meta else None,
        "val_accuracy":           meta.get("val_metrics", {}).get("accuracy") if meta else None,
        "test_accuracy":          meta.get("test_metrics", {}).get("accuracy") if meta else None,
        "precision":              meta.get("test_metrics", {}).get("precision_macro") if meta else None,
        "recall":                 meta.get("test_metrics", {}).get("recall_macro") if meta else None,
        "f1_macro":               meta.get("test_metrics", {}).get("f1_macro") if meta else None,
        "f1_weighted":            meta.get("test_metrics", {}).get("f1_weighted") if meta else None,
        "num_versions":           len(versions),
        "total_predictions":      len(history),
        "recent_predictions":     list(reversed(history))[:5],
    }

    if meta and "test_metrics" in meta:
        cr = meta["test_metrics"].get("classification_report", {})
        per_cat = {}
        for cat in CATEGORIES:
            if cat in cr and isinstance(cr[cat], dict):
                per_cat[cat] = {
                    "precision": cr[cat]["precision"],
                    "recall":    cr[cat]["recall"],
                    "f1":        cr[cat]["f1-score"],
                    "support":   cr[cat]["support"],
                }
        result["per_category"] = per_cat
        result["confusion_matrix"] = meta["test_metrics"].get("confusion_matrix", [])

    if meta and "model_comparison" in meta:
        result["model_comparison"] = meta["model_comparison"]

    return jsonify(result), 200


@dashboard_bp.route("/confusion_matrix_image", methods=["GET"])
def confusion_matrix_image():
    from flask import send_file
    version = "latest"
    meta    = get_model_metadata("latest")
    if meta:
        version = meta.get("version", "latest")
    img_path = os.path.join(ROOT, "reports", "confusion_matrix", f"confusion_matrix_{version}.png")
    if os.path.exists(img_path):
        return send_file(img_path, mimetype="image/png")
    return jsonify({"error": "Image not found"}), 404
