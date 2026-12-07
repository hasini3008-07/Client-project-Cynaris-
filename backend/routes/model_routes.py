"""Model management API routes."""
from flask import Blueprint, request, jsonify
import sys, os

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)

from backend.services.model_service import (
    get_model_metadata, list_model_versions, get_all_versions_summary,
    compare_versions, start_training_async, get_training_status,
)

model_bp = Blueprint("model", __name__)


@model_bp.route("/versions", methods=["GET"])
def versions():
    return jsonify({"versions": list_model_versions()}), 200


@model_bp.route("/metadata", methods=["GET"])
def metadata():
    version = request.args.get("version", "latest")
    meta = get_model_metadata(version)
    if meta is None:
        return jsonify({"error": f"No metadata for version: {version}"}), 404
    return jsonify(meta), 200


@model_bp.route("/all_versions", methods=["GET"])
def all_versions():
    return jsonify({"versions": get_all_versions_summary()}), 200


@model_bp.route("/compare", methods=["GET"])
def compare():
    v1 = request.args.get("v1")
    v2 = request.args.get("v2")
    if not v1 or not v2:
        return jsonify({"error": "v1 and v2 query params required"}), 400
    return jsonify(compare_versions(v1, v2)), 200


@model_bp.route("/train", methods=["POST"])
def train():
    result = start_training_async()
    return jsonify(result), 202


@model_bp.route("/training_status", methods=["GET"])
def training_status():
    return jsonify(get_training_status()), 200


@model_bp.route("/ecommerce_tests", methods=["GET"])
def ecommerce_tests():
    """
    Return the aiml_ecommerce_tests.json records with schema info.
    These are purchase-prediction test cases, NOT category classification labels.
    """
    from config.settings import TESTS_JSON
    import json
    if not os.path.exists(TESTS_JSON):
        return jsonify({"error": "Tests JSON not found"}), 404
    with open(TESTS_JSON, encoding="utf-8") as f:
        data = json.load(f)
    return jsonify({
        "note": "These are purchase-prediction test cases (model_target=purchase_prediction). Not category classification labels.",
        "count": len(data),
        "schema": list(data[0].keys()) if data else [],
        "records": data,
    }), 200
