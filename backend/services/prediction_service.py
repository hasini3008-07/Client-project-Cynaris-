"""
Prediction service — wraps model loading and inference.
Maintains a prediction history in-memory (backed by JSON).
"""
from __future__ import annotations
import json
import os
import sys
from datetime import datetime
from typing import Any, Dict, List

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)

import joblib
import numpy as np

from config.settings import MODELS_DIR
from src.utils.logger import get_logger

logger = get_logger(__name__)

HISTORY_FILE = os.path.join(ROOT, "data", "processed", "prediction_history.json")

# Module-level pipeline cache
_pipeline_cache: Dict[str, Any] = {}


def _load_pipeline(version: str = "latest"):
    if version in _pipeline_cache:
        return _pipeline_cache[version]

    version_dir = os.path.join(MODELS_DIR, version)
    if not os.path.exists(version_dir):
        raise FileNotFoundError(f"Model version not found: {version}")

    model_files = sorted([f for f in os.listdir(version_dir) if f.startswith("model_") and f.endswith(".joblib")])
    vec_files   = sorted([f for f in os.listdir(version_dir) if f.startswith("tfidf_") and f.endswith(".joblib")])

    if not model_files or not vec_files:
        raise FileNotFoundError(f"Model or vectorizer missing in {version_dir}")

    model = joblib.load(os.path.join(version_dir, model_files[0]))
    vec   = joblib.load(os.path.join(version_dir, vec_files[0]))
    _pipeline_cache[version] = (model, vec)
    logger.info("Pipeline loaded for version: %s", version)
    return model, vec


def _preprocess(text: str) -> str:
    import re
    import nltk
    from nltk.corpus import stopwords
    from nltk.stem import WordNetLemmatizer
    from nltk.tokenize import word_tokenize

    for resource, name in [
        ("tokenizers/punkt_tab", "punkt_tab"),
        ("corpora/stopwords",    "stopwords"),
        ("corpora/wordnet",      "wordnet"),
    ]:
        try:
            nltk.data.find(resource)
        except LookupError:
            nltk.download(name, quiet=True)

    stop_words = set(stopwords.words("english"))
    lemmatizer = WordNetLemmatizer()

    text = re.sub(r"[^a-zA-Z0-9\s]", " ", text.lower())
    tokens = word_tokenize(text)
    tokens = [t for t in tokens if t.isalpha() and t not in stop_words]
    tokens = [lemmatizer.lemmatize(t) for t in tokens]
    return " ".join(tokens)


def predict(title: str, description: str, version: str = "latest") -> Dict[str, Any]:
    """Run prediction and return structured result."""
    if not title.strip() and not description.strip():
        raise ValueError("Title and description cannot both be empty.")

    model, vec = _load_pipeline(version)

    combined = f"{title.strip()} {description.strip()}"
    cleaned  = _preprocess(combined)
    X        = vec.transform([cleaned])

    pred_label = model.predict(X)[0]

    # Confidence
    top3: List[Dict] = []
    confidence: float = 0.0

    if hasattr(model, "predict_proba"):
        proba   = model.predict_proba(X)[0]
        classes = list(model.classes_)
        idx_sorted = np.argsort(proba)[::-1]
        confidence = float(proba[idx_sorted[0]])
        top3 = [{"category": classes[i], "confidence": round(float(proba[i]), 4)} for i in idx_sorted[:3]]
    elif hasattr(model, "decision_function"):
        scores  = model.decision_function(X)[0]
        classes = list(model.classes_)
        exp_sc  = np.exp(scores - scores.max())
        proba   = (exp_sc / exp_sc.sum())
        idx_sorted = np.argsort(proba)[::-1]
        confidence = float(proba[idx_sorted[0]])
        top3 = [{"category": classes[i], "confidence": round(float(proba[i]), 4)} for i in idx_sorted[:3]]

    result = {
        "id":                  _next_id(),
        "predicted_category":  pred_label,
        "confidence":          round(confidence, 4),
        "confidence_pct":      round(confidence * 100, 2),
        "top3":                top3,
        "version":             version,
        "input_title":         title,
        "input_description":   description,
        "timestamp":           datetime.now().isoformat(),
    }

    _append_history(result)
    return result


def _next_id() -> int:
    history = load_history()
    return len(history) + 1


def load_history() -> List[Dict]:
    if not os.path.exists(HISTORY_FILE):
        return []
    try:
        with open(HISTORY_FILE, encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return []


def _append_history(result: Dict) -> None:
    history = load_history()
    history.append(result)
    os.makedirs(os.path.dirname(HISTORY_FILE), exist_ok=True)
    with open(HISTORY_FILE, "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2)


def clear_history() -> None:
    if os.path.exists(HISTORY_FILE):
        os.remove(HISTORY_FILE)
    logger.info("Prediction history cleared.")


def delete_history_entry(entry_id: int) -> bool:
    history = load_history()
    new_history = [h for h in history if h.get("id") != entry_id]
    if len(new_history) == len(history):
        return False
    with open(HISTORY_FILE, "w", encoding="utf-8") as f:
        json.dump(new_history, f, indent=2)
    return True


def invalidate_cache():
    global _pipeline_cache
    _pipeline_cache.clear()
    logger.info("Pipeline cache cleared.")
