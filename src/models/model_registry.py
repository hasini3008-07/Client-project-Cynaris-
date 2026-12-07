"""
Model registry — tracks all saved versions and their metadata.
"""
from __future__ import annotations
import json
import os
from datetime import datetime
from typing import Dict, List, Any

from config.settings import MODEL_METADATA_DIR, MODELS_DIR
from src.utils.logger import get_logger

logger = get_logger(__name__)


def list_versions() -> List[str]:
    """Return sorted list of saved version names (e.g. ['v1', 'v2'])."""
    versions = []
    if os.path.exists(MODELS_DIR):
        for entry in os.listdir(MODELS_DIR):
            if entry.startswith("v") and entry != "latest" and os.path.isdir(os.path.join(MODELS_DIR, entry)):
                versions.append(entry)
    versions.sort(key=lambda v: int(v[1:]))
    return versions


def get_metadata(version: str = "latest") -> Dict[str, Any] | None:
    """Load metadata JSON for a given version."""
    fname = f"metadata_{version}.json"
    path  = os.path.join(MODEL_METADATA_DIR, fname)
    if not os.path.exists(path):
        logger.warning("Metadata not found for version: %s", version)
        return None
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def get_latest_version() -> str | None:
    """Return the latest version string."""
    versions = list_versions()
    return versions[-1] if versions else None


def get_all_metadata() -> List[Dict[str, Any]]:
    """Load metadata for all versions."""
    result = []
    for ver in list_versions():
        meta = get_metadata(ver)
        if meta:
            result.append(meta)
    return result


def compare_versions(v1: str, v2: str) -> Dict[str, Any]:
    """Side-by-side comparison of two model versions."""
    m1 = get_metadata(v1)
    m2 = get_metadata(v2)
    if m1 is None or m2 is None:
        raise ValueError(f"Could not load metadata for {v1} or {v2}")

    def _extract(m):
        return {
            "version":      m.get("version"),
            "model_name":   m.get("model_name"),
            "training_date":m.get("training_date"),
            "val_accuracy": m.get("val_metrics", {}).get("accuracy"),
            "test_accuracy":m.get("test_metrics", {}).get("accuracy"),
            "f1_macro":     m.get("test_metrics", {}).get("f1_macro"),
            "f1_weighted":  m.get("test_metrics", {}).get("f1_weighted"),
        }

    return {"version_a": _extract(m1), "version_b": _extract(m2)}
