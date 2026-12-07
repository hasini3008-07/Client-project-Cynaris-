"""
ShopSmart Retail — Flask Application Factory.
"""
from __future__ import annotations
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from flask import Flask, render_template, jsonify, request, send_from_directory
from flask_cors import CORS

from config.settings import FLASK_HOST, FLASK_PORT, FLASK_DEBUG, SECRET_KEY
from backend.routes.prediction_routes import prediction_bp
from backend.routes.model_routes       import model_bp
from backend.routes.dashboard_routes   import dashboard_bp
from src.utils.logger import get_logger

logger = get_logger(__name__)


def create_app() -> Flask:
    app = Flask(
        __name__,
        template_folder=os.path.join(ROOT, "frontend", "templates"),
        static_folder=os.path.join(ROOT, "frontend", "static"),
    )
    app.secret_key = SECRET_KEY
    CORS(app)

    # ── API blueprints ────────────────────────────────────────────────
    app.register_blueprint(prediction_bp, url_prefix="/api")
    app.register_blueprint(model_bp,      url_prefix="/api/model")
    app.register_blueprint(dashboard_bp,  url_prefix="/api/dashboard")

    # ── Page routes ───────────────────────────────────────────────────
    @app.route("/")
    def index():
        return render_template("index.html")

    @app.route("/dashboard")
    def dashboard():
        return render_template("dashboard.html")

    @app.route("/predict")
    def predict_page():
        return render_template("prediction.html")

    @app.route("/evaluation")
    def evaluation():
        return render_template("evaluation.html")

    @app.route("/history")
    def history():
        return render_template("prediction.html")  # history tab is embedded

    @app.route("/about")
    def about():
        return render_template("index.html")  # scroll to about section

    # ── CSV Upload ────────────────────────────────────────────────────
    @app.route("/api/upload_csv", methods=["POST"])
    def upload_csv():
        if "file" not in request.files:
            return jsonify({"error": "No file part"}), 400
        f = request.files["file"]
        if f.filename == "":
            return jsonify({"error": "No file selected"}), 400
        if not f.filename.endswith(".csv"):
            return jsonify({"error": "File must be a CSV"}), 400

        import pandas as pd
        from io import StringIO
        content = f.read().decode("utf-8", errors="replace")
        try:
            df = pd.read_csv(StringIO(content))
        except Exception as e:
            return jsonify({"error": f"Could not parse CSV: {e}"}), 400

        required_cols = {"product_title", "description", "category"}
        missing = required_cols - set(df.columns)
        if missing:
            return jsonify({"error": f"Missing required columns: {missing}", "found_columns": list(df.columns)}), 400

        # Save as new dataset (non-destructive)
        from config.settings import DATA_PROCESSED_DIR
        import os
        upload_path = os.path.join(DATA_PROCESSED_DIR, "uploaded_dataset.csv")
        df.to_csv(upload_path, index=False)

        return jsonify({
            "success": True,
            "rows":    len(df),
            "columns": list(df.columns),
            "message": f"CSV uploaded: {len(df)} rows",
        }), 200

    # ── Health check ──────────────────────────────────────────────────
    @app.route("/health")
    def health():
        return jsonify({"status": "ok", "service": "ShopSmart Retail ML"}), 200

    logger.info("Flask app created.")
    return app
