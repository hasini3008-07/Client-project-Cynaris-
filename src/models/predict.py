"""
Inference module — load saved pipeline and predict a single product.
"""
from __future__ import annotations
import os
import numpy as np
from typing import Any, Dict, List, Tuple

import joblib

from config.settings import MODELS_DIR, CATEGORIES
from src.preprocessing.text_preprocessor import preprocess_text
from src.utils.logger import get_logger

logger = get_logger(__name__)

# Module-level cache so the model is loaded once per process
_cache: Dict[str, Any] = {}


def _load_pipeline(version: str = "latest") -> Tuple[Any, Any]:
    """Load model + vectorizer for the given version."""
    global _cache
    cache_key = f"pipeline_{version}"
    if cache_key in _cache:
        return _cache[cache_key]

    version_dir = os.path.join(MODELS_DIR, version)
    if not os.path.exists(version_dir):
        raise FileNotFoundError(f"Model version directory not found: {version_dir}")

    # Find model file
    model_files = [f for f in os.listdir(version_dir) if f.startswith("model_") and f.endswith(".joblib")]
    vec_files   = [f for f in os.listdir(version_dir) if f.startswith("tfidf_") and f.endswith(".joblib")]

    if not model_files:
        raise FileNotFoundError(f"No model file in {version_dir}")
    if not vec_files:
        raise FileNotFoundError(f"No vectorizer file in {version_dir}")

    model = joblib.load(os.path.join(version_dir, model_files[0]))
    vec   = joblib.load(os.path.join(version_dir, vec_files[0]))
    logger.info("Pipeline loaded — version: %s", version)

    _cache[cache_key] = (model, vec)
    return model, vec


def predict_single(
    title: str,
    description: str,
    version: str = "latest",
) -> Dict[str, Any]:
    """
    Predict category for one product.

    Returns:
        {
            predicted_category: str,
            confidence: float,
            top3: [{"category": str, "confidence": float}, ...],
            version: str,
        }
    """
    if not title.strip() and not description.strip():
        raise ValueError("Both title and description are empty.")

    model, vec = _load_pipeline(version)

    combined = f"{title.strip()} {description.strip()}"
    cleaned  = preprocess_text(combined)
    X        = vec.transform([cleaned])

    # Predicted class
    pred_label = model.predict(X)[0]

    # Confidence — use predict_proba if available; else decision_function
    top3: List[Dict[str, Any]] = []
    confidence: float = 0.0

    if hasattr(model, "predict_proba"):
        proba = model.predict_proba(X)[0]
        classes = model.classes_
        idx_sorted = np.argsort(proba)[::-1]
        confidence = float(proba[idx_sorted[0]])
        top3 = [
            {"category": classes[i], "confidence": round(float(proba[i]), 4)}
            for i in idx_sorted[:3]
        ]
    elif hasattr(model, "decision_function"):
        scores = model.decision_function(X)[0]
        classes = model.classes_
        # Softmax-like normalisation for display purposes
        exp_scores = np.exp(scores - scores.max())
        proba = exp_scores / exp_scores.sum()
        idx_sorted = np.argsort(proba)[::-1]
        confidence = float(proba[idx_sorted[0]])
        top3 = [
            {"category": classes[i], "confidence": round(float(proba[i]), 4)}
            for i in idx_sorted[:3]
        ]
    else:
        confidence = 1.0
        top3 = [{"category": pred_label, "confidence": 1.0}]

    return {
        "predicted_category": pred_label,
        "confidence":         round(confidence, 4),
        "top3":               top3,
        "version":            version,
    }


def invalidate_cache():
    """Call after a new model is trained to force reload."""
    global _cache
    _cache.clear()
    logger.info("Prediction cache cleared.")
