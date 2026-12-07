"""Prediction API routes."""
from flask import Blueprint, request, jsonify
import sys, os

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)

from backend.services.prediction_service import predict, load_history, clear_history, delete_history_entry

prediction_bp = Blueprint("prediction", __name__)


@prediction_bp.route("/predict", methods=["POST"])
def predict_category():
    data  = request.get_json(silent=True) or {}
    title = data.get("title", "").strip()
    desc  = data.get("description", "").strip()

    if not title and not desc:
        return jsonify({"error": "title or description is required"}), 400

    try:
        result = predict(title, desc)
        return jsonify({"success": True, "result": result}), 200
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@prediction_bp.route("/history", methods=["GET"])
def get_history():
    history = load_history()
    # Return most recent first
    return jsonify({"history": list(reversed(history)), "count": len(history)}), 200


@prediction_bp.route("/history", methods=["DELETE"])
def delete_history():
    clear_history()
    return jsonify({"success": True, "message": "History cleared"}), 200


@prediction_bp.route("/history/<int:entry_id>", methods=["DELETE"])
def delete_history_item(entry_id):
    success = delete_history_entry(entry_id)
    if success:
        return jsonify({"success": True}), 200
    return jsonify({"error": f"Entry {entry_id} not found"}), 404
