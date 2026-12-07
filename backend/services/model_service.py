"""
Model service — training, versioning, metadata, comparison.
"""
from __future__ import annotations
import json
import os
import sys
import threading
from datetime import datetime
from typing import Any, Dict, List, Optional

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)

from config.settings import MODEL_METADATA_DIR, MODELS_DIR, PROCESSED_CSV
from src.utils.logger import get_logger

logger = get_logger(__name__)

# Training status (in-memory, single process)
_training_status: Dict[str, Any] = {
    "is_training": False,
    "status":      "idle",
    "message":     "No training has been run yet.",
    "version":     None,
    "started_at":  None,
    "finished_at": None,
    "result":      None,
}


def get_training_status() -> Dict[str, Any]:
    return dict(_training_status)


def get_model_metadata(version: str = "latest") -> Optional[Dict]:
    path = os.path.join(MODEL_METADATA_DIR, f"metadata_{version}.json")
    if not os.path.exists(path):
        return None
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def list_model_versions() -> List[str]:
    versions = []
    if os.path.exists(MODELS_DIR):
        for entry in os.listdir(MODELS_DIR):
            if entry.startswith("v") and entry != "latest" and os.path.isdir(os.path.join(MODELS_DIR, entry)):
                try:
                    versions.append(entry)
                except Exception:
                    pass
    versions.sort(key=lambda v: int(v[1:]))
    return versions


def get_all_versions_summary() -> List[Dict]:
    result = []
    for ver in list_model_versions():
        meta = get_model_metadata(ver)
        if meta:
            result.append({
                "version":        meta.get("version"),
                "model_name":     meta.get("model_name"),
                "training_date":  meta.get("training_date"),
                "val_accuracy":   meta.get("val_metrics", {}).get("accuracy"),
                "test_accuracy":  meta.get("test_metrics", {}).get("accuracy"),
                "f1_macro":       meta.get("test_metrics", {}).get("f1_macro"),
                "train_size":     meta.get("train_size"),
            })
    return result


def compare_versions(v1: str, v2: str) -> Dict:
    m1 = get_model_metadata(v1)
    m2 = get_model_metadata(v2)
    if not m1 or not m2:
        return {"error": f"Could not load metadata for {v1} or {v2}"}

    def _extract(m):
        return {
            "version":       m.get("version"),
            "model_name":    m.get("model_name"),
            "training_date": m.get("training_date"),
            "val_accuracy":  m.get("val_metrics", {}).get("accuracy"),
            "test_accuracy": m.get("test_metrics", {}).get("accuracy"),
            "f1_macro":      m.get("test_metrics", {}).get("f1_macro"),
            "f1_weighted":   m.get("test_metrics", {}).get("f1_weighted"),
            "precision":     m.get("test_metrics", {}).get("precision_macro"),
            "recall":        m.get("test_metrics", {}).get("recall_macro"),
        }
    return {"version_a": _extract(m1), "version_b": _extract(m2)}


def start_training_async(csv_path: str = PROCESSED_CSV) -> Dict:
    """Launch training in a background thread."""
    global _training_status
    if _training_status["is_training"]:
        return {"error": "Training already in progress.", "status": "busy"}

    _training_status.update({
        "is_training": True,
        "status":      "running",
        "message":     "Training started …",
        "started_at":  datetime.now().isoformat(),
        "finished_at": None,
        "result":      None,
        "version":     None,
    })

    thread = threading.Thread(target=_training_worker, args=(csv_path,), daemon=True)
    thread.start()
    return {"status": "started", "message": "Training running in background."}


def _training_worker(csv_path: str):
    global _training_status
    try:
        import warnings; warnings.filterwarnings("ignore")
        import pandas as pd, numpy as np, joblib, re
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.linear_model import LogisticRegression
        from sklearn.naive_bayes import MultinomialNB
        from sklearn.svm import LinearSVC
        from sklearn.model_selection import StratifiedShuffleSplit
        from sklearn.metrics import (accuracy_score, f1_score, precision_score, recall_score,
                                     classification_report, confusion_matrix)
        import nltk
        from nltk.corpus import stopwords
        from nltk.stem import WordNetLemmatizer
        from nltk.tokenize import word_tokenize

        for res, name in [("tokenizers/punkt_tab","punkt_tab"),("corpora/stopwords","stopwords"),("corpora/wordnet","wordnet")]:
            try: nltk.data.find(res)
            except LookupError: nltk.download(name, quiet=True)

        stop_words = set(stopwords.words("english"))
        lemmatizer = WordNetLemmatizer()

        CATEGORIES = [
            "Electronics","Fashion","Home & Kitchen","Books","Beauty & Personal Care",
            "Sports & Outdoors","Toys & Games","Health & Wellness","Automotive",
            "Grocery & Food","Office Supplies","Pet Supplies",
        ]

        _training_status["message"] = "Loading processed data …"
        df = pd.read_csv(csv_path)
        X_text = df["cleaned_text"].fillna("")
        y      = df["category"].values

        # Split 70/15/15
        sss1 = StratifiedShuffleSplit(n_splits=1, test_size=0.15, random_state=42)
        for tv_idx, test_idx in sss1.split(X_text, y):
            X_tv, X_te = X_text.iloc[tv_idx], X_text.iloc[test_idx]
            y_tv, y_te = y[tv_idx], y[test_idx]

        sss2 = StratifiedShuffleSplit(n_splits=1, test_size=0.15/0.85, random_state=42)
        for tr_idx, va_idx in sss2.split(X_tv, y_tv):
            X_tr, X_va = X_tv.iloc[tr_idx], X_tv.iloc[va_idx]
            y_tr, y_va = y_tv[tr_idx], y_tv[va_idx]

        _training_status["message"] = "Fitting TF-IDF …"
        vec = TfidfVectorizer(max_features=20000, ngram_range=(1,2), min_df=2, max_df=0.95, sublinear_tf=True)
        Xtr = vec.fit_transform(X_tr)
        Xva = vec.transform(X_va)
        Xte = vec.transform(X_te)

        _training_status["message"] = "Training models …"
        clfs = {
            "naive_bayes":          MultinomialNB(alpha=0.1),
            "logistic_regression":  LogisticRegression(C=5.0, max_iter=1000, solver="lbfgs", random_state=42),
            "linear_svm":           LinearSVC(C=1.0, max_iter=2000, random_state=42),
        }
        comparison = {}
        for name, clf in clfs.items():
            clf.fit(Xtr, y_tr)
            yp = clf.predict(Xva)
            comparison[name] = {
                "model": clf,
                "val_accuracy":    round(float(accuracy_score(y_va, yp)), 4),
                "val_f1_macro":    round(float(f1_score(y_va, yp, average="macro", zero_division=0)), 4),
                "val_f1_weighted": round(float(f1_score(y_va, yp, average="weighted", zero_division=0)), 4),
            }

        best_name = max(comparison, key=lambda n: comparison[n]["val_accuracy"])
        best_clf  = comparison[best_name]["model"]

        # Test evaluation
        yp_te = best_clf.predict(Xte)
        test_metrics = {
            "accuracy":         round(float(accuracy_score(y_te, yp_te)), 4),
            "precision_macro":  round(float(precision_score(y_te, yp_te, average="macro", zero_division=0)), 4),
            "recall_macro":     round(float(recall_score(y_te, yp_te, average="macro", zero_division=0)), 4),
            "f1_macro":         round(float(f1_score(y_te, yp_te, average="macro", zero_division=0)), 4),
            "f1_weighted":      round(float(f1_score(y_te, yp_te, average="weighted", zero_division=0)), 4),
            "classification_report": classification_report(y_te, yp_te, labels=CATEGORIES, output_dict=True, zero_division=0),
            "confusion_matrix": confusion_matrix(y_te, yp_te, labels=CATEGORIES).tolist(),
        }

        # Versioning
        existing = []
        for e in os.listdir(MODELS_DIR):
            if e.startswith("v") and e != "latest" and os.path.isdir(os.path.join(MODELS_DIR, e)):
                try: existing.append(int(e[1:]))
                except: pass
        VERSION = f"v{max(existing, default=0)+1}"

        v_dir = os.path.join(MODELS_DIR, VERSION)
        l_dir = os.path.join(MODELS_DIR, "latest")
        os.makedirs(v_dir, exist_ok=True); os.makedirs(l_dir, exist_ok=True)

        joblib.dump(best_clf,  os.path.join(v_dir, f"model_{VERSION}.joblib"))
        joblib.dump(vec,       os.path.join(v_dir, f"tfidf_{VERSION}.joblib"))
        joblib.dump(best_clf,  os.path.join(l_dir, "model_latest.joblib"))
        joblib.dump(vec,       os.path.join(l_dir, "tfidf_latest.joblib"))

        comp_summary = {n: {k:v for k,v in info.items() if k != "model"} for n,info in comparison.items()}
        metadata = {
            "version": VERSION, "model_name": best_name,
            "training_date": datetime.now().isoformat(),
            "train_size": int(len(y_tr)), "val_size": int(len(y_va)), "test_size": int(len(y_te)),
            "total_records": int(len(y_tr)+len(y_va)+len(y_te)),
            "categories": CATEGORIES,
            "val_metrics": {"accuracy": comparison[best_name]["val_accuracy"],
                            "f1_macro": comparison[best_name]["val_f1_macro"],
                            "f1_weighted": comparison[best_name]["val_f1_weighted"]},
            "test_metrics": test_metrics,
            "model_comparison": comp_summary,
        }

        def _default(o):
            if isinstance(o, (np.integer,)): return int(o)
            if isinstance(o, (np.floating,)): return float(o)
            if isinstance(o, np.ndarray): return o.tolist()
            return str(o)

        os.makedirs(MODEL_METADATA_DIR, exist_ok=True)
        with open(os.path.join(MODEL_METADATA_DIR, f"metadata_{VERSION}.json"), "w") as f:
            json.dump(metadata, f, indent=2, default=_default)
        with open(os.path.join(MODEL_METADATA_DIR, "metadata_latest.json"), "w") as f:
            json.dump(metadata, f, indent=2, default=_default)

        # Invalidate prediction cache
        from backend.services.prediction_service import invalidate_cache
        invalidate_cache()

        _training_status.update({
            "is_training": False,
            "status":      "completed",
            "message":     f"Training complete. Version: {VERSION}",
            "version":     VERSION,
            "finished_at": datetime.now().isoformat(),
            "result":      {
                "version":        VERSION,
                "best_model":     best_name,
                "val_accuracy":   comparison[best_name]["val_accuracy"],
                "test_accuracy":  test_metrics["accuracy"],
                "f1_macro":       test_metrics["f1_macro"],
                "f1_weighted":    test_metrics["f1_weighted"],
            },
        })
        logger.info("Training complete: %s  acc=%.4f", VERSION, test_metrics["accuracy"])

    except Exception as e:
        _training_status.update({
            "is_training": False,
            "status":      "error",
            "message":     f"Training failed: {str(e)}",
            "finished_at": datetime.now().isoformat(),
        })
        logger.error("Training failed: %s", str(e))
