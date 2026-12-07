"""
Self-contained pipeline — no external imports from src/.
Run from ShopSmart_Retail directory.

Steps:
  1. Install dependencies
  2. Week 1: load, clean, preprocess, save
  3. Week 2: TF-IDF, train 3 models, evaluate, save artifacts, generate charts
"""
import subprocess
import sys
import os
import json
import re
import string
import warnings
warnings.filterwarnings("ignore")

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)

DOWNLOADS = r"c:\Users\dhivi\Downloads"

# ─────────────────────────────────────────────────────────────────────────────
# 0. INSTALL DEPENDENCIES
# ─────────────────────────────────────────────────────────────────────────────
PACKAGES = [
    "pandas", "numpy", "scikit-learn", "nltk",
    "joblib", "matplotlib", "seaborn",
    "Flask", "Flask-CORS", "python-dotenv", "openpyxl"
]

print("=" * 65)
print("STEP 0 — Installing dependencies")
print("=" * 65)
for pkg in PACKAGES:
    r = subprocess.run(
        [sys.executable, "-m", "pip", "install", pkg, "-q"],
        capture_output=True, text=True, timeout=120
    )
    status = "OK " if r.returncode == 0 else "ERR"
    print(f"  {status}  {pkg}")

# ─────────────────────────────────────────────────────────────────────────────
# NOW import everything
# ─────────────────────────────────────────────────────────────────────────────
import pandas as pd
import numpy as np
import joblib

import nltk
for resource, name in [
    ("tokenizers/punkt",                       "punkt"),
    ("tokenizers/punkt_tab",                   "punkt_tab"),
    ("corpora/stopwords",                      "stopwords"),
    ("corpora/wordnet",                        "wordnet"),
    ("taggers/averaged_perceptron_tagger",     "averaged_perceptron_tagger"),
]:
    try:
        nltk.data.find(resource)
    except LookupError:
        nltk.download(name, quiet=True)

from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import word_tokenize

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.metrics import (
    accuracy_score, f1_score, precision_score, recall_score,
    classification_report, confusion_matrix
)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from datetime import datetime

# ─────────────────────────────────────────────────────────────────────────────
# PATHS
# ─────────────────────────────────────────────────────────────────────────────
DATA_RAW       = os.path.join(ROOT, "data", "raw")
DATA_PROCESSED = os.path.join(ROOT, "data", "processed")
DATA_VALID     = os.path.join(ROOT, "data", "validation")
ARTIFACTS      = os.path.join(ROOT, "artifacts")
MODELS_DIR     = os.path.join(ARTIFACTS, "models")
VECS_DIR       = os.path.join(ARTIFACTS, "vectorizers")
META_DIR       = os.path.join(ARTIFACTS, "model_metadata")
REPORTS        = os.path.join(ROOT, "reports")
LOGS           = os.path.join(ROOT, "logs")

for d in [DATA_PROCESSED, DATA_VALID, MODELS_DIR, VECS_DIR, META_DIR,
          os.path.join(REPORTS, "model_evaluation"),
          os.path.join(REPORTS, "confusion_matrix"),
          os.path.join(REPORTS, "charts"),
          LOGS]:
    os.makedirs(d, exist_ok=True)

PRODUCTS_CSV  = os.path.join(DATA_RAW, "aiml_shopmart_products.csv")
PROCESSED_CSV = os.path.join(DATA_PROCESSED, "products_processed.csv")

CATEGORIES = [
    "Electronics", "Fashion", "Home & Kitchen", "Books",
    "Beauty & Personal Care", "Sports & Outdoors", "Toys & Games",
    "Health & Wellness", "Automotive", "Grocery & Food",
    "Office Supplies", "Pet Supplies",
]

STOP_WORDS = set(stopwords.words("english"))
LEMMATIZER = WordNetLemmatizer()

# ─────────────────────────────────────────────────────────────────────────────
# WEEK 1 — DATA PREPARATION
# ─────────────────────────────────────────────────────────────────────────────
print("\n" + "=" * 65)
print("WEEK 1 — DATA PREPARATION")
print("=" * 65)

df = pd.read_csv(PRODUCTS_CSV)
print(f"\nLoaded: {df.shape[0]} rows × {df.shape[1]} columns")
print(f"Columns: {list(df.columns)}")
print(f"Duplicates: {df.duplicated().sum()}")
print(f"Missing values:\n{df.isnull().sum().to_string()}")

print(f"\nCategory distribution:")
cat_counts = df["category"].value_counts()
for cat, cnt in cat_counts.items():
    print(f"  {cat:<30} {cnt}")

# ── Clean ───────────────────────────────────────────────────────────────
df_clean = df.copy()
df_clean.drop_duplicates(inplace=True)
df_clean.dropna(subset=["product_id", "product_title", "description", "category"], inplace=True)
for col in ["product_title", "description", "category"]:
    df_clean[col] = df_clean[col].astype(str).str.strip()
df_clean = df_clean[df_clean["category"].isin(CATEGORIES)].copy()
df_clean.reset_index(drop=True, inplace=True)
print(f"\nAfter cleaning: {len(df_clean)} rows")

# ── Category distribution chart ─────────────────────────────────────────
counts = df_clean["category"].value_counts().sort_values(ascending=True)
fig, ax = plt.subplots(figsize=(10, 7))
colors_palette = [
    "#2196F3","#4CAF50","#FF9800","#9C27B0","#F44336",
    "#00BCD4","#FF5722","#795548","#607D8B","#E91E63","#8BC34A","#FFC107"
]
bars = ax.barh(counts.index, counts.values,
               color=colors_palette[:len(counts)], edgecolor="white", height=0.7)
ax.bar_label(bars, padding=4, fontsize=10, fontweight="bold")
ax.set_xlabel("Number of Products", fontsize=11)
ax.set_title("ShopSmart Retail — Category Distribution", fontsize=13, fontweight="bold")
ax.set_xlim(0, counts.max() * 1.15)
ax.spines[["top","right"]].set_visible(False)
ax.grid(axis="x", linestyle="--", alpha=0.4)
plt.tight_layout()
chart_path = os.path.join(REPORTS, "charts", "category_distribution.png")
plt.savefig(chart_path, dpi=150, bbox_inches="tight")
plt.close()
print(f"Category distribution chart: {chart_path}")

# ── NLP preprocessing ───────────────────────────────────────────────────
def clean_text(text: str) -> str:
    text = str(text)
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"https?://\S+|www\.\S+", " ", text)
    text = re.sub(r"[^a-zA-Z0-9\s]", " ", text)
    text = text.lower()
    text = re.sub(r"\s+", " ", text).strip()
    return text

def preprocess_text(text: str) -> str:
    cleaned = clean_text(text)
    tokens  = word_tokenize(cleaned)
    tokens  = [t for t in tokens if t.isalpha() and t not in STOP_WORDS]
    tokens  = [LEMMATIZER.lemmatize(t) for t in tokens]
    return " ".join(tokens)

print("\nPreprocessing texts (NLP) …")
df_clean["combined_text"] = (
    df_clean["product_title"].astype(str) + " " +
    df_clean["description"].astype(str)
)
df_clean["cleaned_text"] = df_clean["combined_text"].apply(preprocess_text)

empty_count = (df_clean["cleaned_text"].str.strip() == "").sum()
print(f"  Empty cleaned texts: {empty_count}")
print(f"  Sample cleaned: {df_clean['cleaned_text'].iloc[0][:100]}")

# ── Save processed ──────────────────────────────────────────────────────
df_clean.to_csv(PROCESSED_CSV, index=False)
print(f"\nProcessed data saved → {PROCESSED_CSV}  ({len(df_clean)} rows)")
print("Week 1 complete.")

# ─────────────────────────────────────────────────────────────────────────────
# WEEK 2 — MODEL TRAINING & EVALUATION
# ─────────────────────────────────────────────────────────────────────────────
print("\n" + "=" * 65)
print("WEEK 2 — MODEL TRAINING & EVALUATION")
print("=" * 65)

df_proc = pd.read_csv(PROCESSED_CSV)
X_text = df_proc["cleaned_text"].fillna("")
y      = df_proc["category"].values

# ── Stratified split (70 / 15 / 15) ─────────────────────────────────────
sss_test = StratifiedShuffleSplit(n_splits=1, test_size=0.15, random_state=42)
for tv_idx, test_idx in sss_test.split(X_text, y):
    X_tv, X_test_raw = X_text.iloc[tv_idx], X_text.iloc[test_idx]
    y_tv, y_test     = y[tv_idx], y[test_idx]

val_frac = 0.15 / 0.85
sss_val = StratifiedShuffleSplit(n_splits=1, test_size=val_frac, random_state=42)
for train_idx, val_idx in sss_val.split(X_tv, y_tv):
    X_train_raw, X_val_raw = X_tv.iloc[train_idx], X_tv.iloc[val_idx]
    y_train, y_val         = y_tv[train_idx], y_tv[val_idx]

print(f"\nSplit — Train: {len(y_train)} | Val: {len(y_val)} | Test: {len(y_test)}")

# Save splits
df_proc.iloc[tv_idx].iloc[train_idx].to_csv(os.path.join(DATA_VALID, "train_split.csv"), index=False)
df_proc.iloc[tv_idx].iloc[val_idx].to_csv(  os.path.join(DATA_VALID, "val_split.csv"),   index=False)
df_proc.iloc[test_idx].to_csv(              os.path.join(DATA_VALID, "test_split.csv"),  index=False)

# ── TF-IDF (fit on TRAIN only) ───────────────────────────────────────────
print("\nFitting TF-IDF …")
vectorizer = TfidfVectorizer(
    max_features=20000,
    ngram_range=(1, 2),
    min_df=2,
    max_df=0.95,
    sublinear_tf=True,
    strip_accents="unicode",
    analyzer="word",
)
X_train = vectorizer.fit_transform(X_train_raw)
X_val   = vectorizer.transform(X_val_raw)
X_test  = vectorizer.transform(X_test_raw)
print(f"  Vocabulary: {len(vectorizer.vocabulary_):,} tokens")
print(f"  X_train: {X_train.shape}")

# ── Train models ─────────────────────────────────────────────────────────
models = {
    "naive_bayes": MultinomialNB(alpha=0.1),
    "logistic_regression": LogisticRegression(
        C=5.0, max_iter=1000, solver="lbfgs", random_state=42
    ),
    "linear_svm": LinearSVC(C=1.0, max_iter=2000, random_state=42),
}

print("\n── Validation Results ──")
comparison = {}
for name, clf in models.items():
    clf.fit(X_train, y_train)
    y_pred_val = clf.predict(X_val)
    acc = accuracy_score(y_val, y_pred_val)
    f1m = f1_score(y_val, y_pred_val, average="macro",    zero_division=0)
    f1w = f1_score(y_val, y_pred_val, average="weighted", zero_division=0)
    comparison[name] = {
        "model": clf,
        "val_accuracy":    round(acc, 4),
        "val_f1_macro":    round(f1m, 4),
        "val_f1_weighted": round(f1w, 4),
    }
    print(f"  {name:<25}  acc={acc:.4f}  f1_macro={f1m:.4f}  f1_weighted={f1w:.4f}")

# ── Select best ──────────────────────────────────────────────────────────
best_name = max(comparison, key=lambda n: comparison[n]["val_accuracy"])
best_clf  = comparison[best_name]["model"]
print(f"\nBest model: {best_name}  (val_acc={comparison[best_name]['val_accuracy']:.4f})")

# ── Test evaluation (untouched set) ─────────────────────────────────────
y_pred_test = best_clf.predict(X_test)
test_acc  = accuracy_score(y_test, y_pred_test)
test_prec = precision_score(y_test, y_pred_test, average="macro",    zero_division=0)
test_rec  = recall_score(   y_test, y_pred_test, average="macro",    zero_division=0)
test_f1m  = f1_score(       y_test, y_pred_test, average="macro",    zero_division=0)
test_f1w  = f1_score(       y_test, y_pred_test, average="weighted", zero_division=0)
test_report = classification_report(y_test, y_pred_test, labels=CATEGORIES, output_dict=True, zero_division=0)
test_cm     = confusion_matrix(y_test, y_pred_test, labels=CATEGORIES).tolist()

print(f"\n── Test Set Results ──")
print(f"  Accuracy    : {test_acc:.4f}")
print(f"  Precision   : {test_prec:.4f}")
print(f"  Recall      : {test_rec:.4f}")
print(f"  F1-macro    : {test_f1m:.4f}")
print(f"  F1-weighted : {test_f1w:.4f}")

if test_acc < 0.82:
    print(f"\n  ⚠ Accuracy {test_acc:.4f} below 0.82 target — reporting actual result.")
else:
    print(f"\n  ✓ Target accuracy (≥ 0.82) achieved: {test_acc:.4f}")

# ── Full classification report ───────────────────────────────────────────
print("\n── Per-Category Classification Report (Test) ──")
print(f"{'Category':<30} {'Precision':>10} {'Recall':>10} {'F1':>10} {'Support':>10}")
print("─" * 65)
for cat in CATEGORIES:
    if cat in test_report:
        s = test_report[cat]
        print(f"{cat:<30} {s['precision']:>10.4f} {s['recall']:>10.4f} "
              f"{s['f1-score']:>10.4f} {int(s['support']):>10}")
print("─" * 65)
for agg in ("macro avg", "weighted avg"):
    if agg in test_report:
        s = test_report[agg]
        print(f"{agg:<30} {s['precision']:>10.4f} {s['recall']:>10.4f} "
              f"{s['f1-score']:>10.4f} {int(s['support']):>10}")

# ── Determine version ─────────────────────────────────────────────────────
existing_versions = []
for entry in os.listdir(MODELS_DIR):
    if entry.startswith("v") and entry != "latest" and os.path.isdir(os.path.join(MODELS_DIR, entry)):
        try:
            existing_versions.append(int(entry[1:]))
        except ValueError:
            pass
version_num = max(existing_versions, default=0) + 1
VERSION = f"v{version_num}"
print(f"\nSaving as version: {VERSION}")

version_dir = os.path.join(MODELS_DIR, VERSION)
latest_dir  = os.path.join(MODELS_DIR, "latest")
os.makedirs(version_dir, exist_ok=True)
os.makedirs(latest_dir,  exist_ok=True)

# ── Save model + vectorizer ───────────────────────────────────────────────
model_path = os.path.join(version_dir, f"model_{VERSION}.joblib")
vec_path   = os.path.join(version_dir, f"tfidf_{VERSION}.joblib")
joblib.dump(best_clf,    model_path)
joblib.dump(vectorizer,  vec_path)
joblib.dump(best_clf,    os.path.join(latest_dir, "model_latest.joblib"))
joblib.dump(vectorizer,  os.path.join(latest_dir, "tfidf_latest.joblib"))
# Also save vectorizer in vectorizers dir
joblib.dump(vectorizer,  os.path.join(VECS_DIR, f"tfidf_{VERSION}.joblib"))

print(f"  Model      → {model_path}")
print(f"  Vectorizer → {vec_path}")

# ── Metadata JSON ─────────────────────────────────────────────────────────
comparison_summary = {
    name: {
        "val_accuracy":    info["val_accuracy"],
        "val_f1_macro":    info["val_f1_macro"],
        "val_f1_weighted": info["val_f1_weighted"],
    }
    for name, info in comparison.items()
}

metadata = {
    "version":       VERSION,
    "model_name":    best_name,
    "training_date": datetime.now().isoformat(),
    "train_size":    int(len(y_train)),
    "val_size":      int(len(y_val)),
    "test_size":     int(len(y_test)),
    "total_records": int(len(y_train) + len(y_val) + len(y_test)),
    "categories":    CATEGORIES,
    "val_metrics": {
        "accuracy":    comparison[best_name]["val_accuracy"],
        "f1_macro":    comparison[best_name]["val_f1_macro"],
        "f1_weighted": comparison[best_name]["val_f1_weighted"],
    },
    "test_metrics": {
        "accuracy":          round(float(test_acc),  4),
        "precision_macro":   round(float(test_prec), 4),
        "recall_macro":      round(float(test_rec),  4),
        "f1_macro":          round(float(test_f1m),  4),
        "f1_weighted":       round(float(test_f1w),  4),
        "classification_report": test_report,
        "confusion_matrix":  test_cm,
    },
    "model_comparison": comparison_summary,
    "tfidf_config": {
        "max_features": 20000, "ngram_range": [1, 2],
        "min_df": 2, "max_df": 0.95, "sublinear_tf": True,
    },
}

def _default(obj):
    import numpy as np
    if isinstance(obj, (np.integer,)):  return int(obj)
    if isinstance(obj, (np.floating,)): return float(obj)
    if isinstance(obj, np.ndarray):     return obj.tolist()
    return str(obj)

meta_path = os.path.join(META_DIR, f"metadata_{VERSION}.json")
with open(meta_path, "w") as f:
    json.dump(metadata, f, indent=2, default=_default)
with open(os.path.join(META_DIR, "metadata_latest.json"), "w") as f:
    json.dump(metadata, f, indent=2, default=_default)
print(f"  Metadata   → {meta_path}")

# ── CHARTS ───────────────────────────────────────────────────────────────
# 1. Confusion matrix
cm_array = np.array(test_cm)
cm_norm  = cm_array.astype(float) / np.where(cm_array.sum(axis=1, keepdims=True) == 0, 1, cm_array.sum(axis=1, keepdims=True))

fig, axes = plt.subplots(1, 2, figsize=(22, 9))
fig.suptitle(f"Confusion Matrix — ShopSmart Retail ({VERSION})", fontsize=14, fontweight="bold")

sns.heatmap(cm_array, annot=True, fmt="d", cmap="Blues",
            xticklabels=CATEGORIES, yticklabels=CATEGORIES,
            ax=axes[0], linewidths=0.5)
axes[0].set_title("Raw Counts")
axes[0].set_xlabel("Predicted")
axes[0].set_ylabel("True")
axes[0].tick_params(axis="x", rotation=45)

sns.heatmap(cm_norm, annot=True, fmt=".2f", cmap="YlOrRd",
            xticklabels=CATEGORIES, yticklabels=CATEGORIES,
            ax=axes[1], linewidths=0.5, vmin=0, vmax=1)
axes[1].set_title("Normalised (Row-wise)")
axes[1].set_xlabel("Predicted")
axes[1].set_ylabel("True")
axes[1].tick_params(axis="x", rotation=45)

plt.tight_layout(rect=[0, 0, 1, 0.96])
cm_path = os.path.join(REPORTS, "confusion_matrix", f"confusion_matrix_{VERSION}.png")
plt.savefig(cm_path, dpi=150, bbox_inches="tight")
plt.close()
print(f"\nConfusion matrix → {cm_path}")

# 2. Model comparison
model_names = list(comparison_summary.keys())
x     = np.arange(len(model_names))
width = 0.25

fig, ax = plt.subplots(figsize=(11, 6))
vals_acc = [comparison_summary[m]["val_accuracy"]    for m in model_names]
vals_f1m = [comparison_summary[m]["val_f1_macro"]    for m in model_names]
vals_f1w = [comparison_summary[m]["val_f1_weighted"] for m in model_names]

r1 = ax.bar(x - width, vals_acc, width, label="Val Accuracy",    color="#2196F3", edgecolor="white")
r2 = ax.bar(x,         vals_f1m, width, label="Val F1-Macro",    color="#4CAF50", edgecolor="white")
r3 = ax.bar(x + width, vals_f1w, width, label="Val F1-Weighted", color="#FF9800", edgecolor="white")
for rects in [r1, r2, r3]:
    ax.bar_label(rects, fmt="%.3f", padding=2, fontsize=8.5)

ax.set_title(f"Model Comparison — Validation Set ({VERSION})", fontsize=13, fontweight="bold")
ax.set_xticks(x)
ax.set_xticklabels([n.replace("_", " ").title() for n in model_names])
ax.set_ylim(0, 1.1)
ax.legend(); ax.spines[["top","right"]].set_visible(False)
ax.grid(axis="y", linestyle="--", alpha=0.4)
plt.tight_layout()
comp_path = os.path.join(REPORTS, "charts", f"model_comparison_{VERSION}.png")
plt.savefig(comp_path, dpi=150, bbox_inches="tight")
plt.close()
print(f"Model comparison  → {comp_path}")

# 3. Per-class metrics
skip = {"accuracy", "macro avg", "weighted avg"}
cats_sorted = sorted([k for k in test_report if k not in skip and isinstance(test_report[k], dict)])
precs = [test_report[c]["precision"] for c in cats_sorted]
recs  = [test_report[c]["recall"]    for c in cats_sorted]
f1s   = [test_report[c]["f1-score"]  for c in cats_sorted]

x2    = np.arange(len(cats_sorted))
fig, ax = plt.subplots(figsize=(16, 7))
ax.bar(x2 - width, precs, width, label="Precision", color="#2196F3", edgecolor="white")
ax.bar(x2,         recs,  width, label="Recall",    color="#4CAF50", edgecolor="white")
ax.bar(x2 + width, f1s,   width, label="F1-Score",  color="#FF9800", edgecolor="white")
ax.set_title(f"Per-Category Performance — Test Set ({VERSION})", fontsize=13, fontweight="bold")
ax.set_xticks(x2)
ax.set_xticklabels(cats_sorted, rotation=35, ha="right", fontsize=9)
ax.set_ylim(0, 1.1); ax.legend(); ax.spines[["top","right"]].set_visible(False)
ax.grid(axis="y", linestyle="--", alpha=0.4)
plt.tight_layout()
pc_path = os.path.join(REPORTS, "charts", f"per_class_metrics_{VERSION}.png")
plt.savefig(pc_path, dpi=150, bbox_inches="tight")
plt.close()
print(f"Per-class chart   → {pc_path}")

# ── SUMMARY ───────────────────────────────────────────────────────────────
print("\n" + "=" * 65)
print("PIPELINE COMPLETE — SUMMARY")
print("=" * 65)
print(f"  Best model       : {best_name}")
print(f"  Version          : {VERSION}")
print(f"  Val accuracy     : {comparison[best_name]['val_accuracy']:.4f}")
print(f"  Test accuracy    : {test_acc:.4f}")
print(f"  Test precision   : {test_prec:.4f}")
print(f"  Test recall      : {test_rec:.4f}")
print(f"  Test F1-macro    : {test_f1m:.4f}")
print(f"  Test F1-weighted : {test_f1w:.4f}")
print(f"  Train size       : {len(y_train)}")
print(f"  Val size         : {len(y_val)}")
print(f"  Test size        : {len(y_test)}")
print(f"  Vocabulary       : {len(vectorizer.vocabulary_):,}")
print("=" * 65)
print("All artifacts saved. Ready for Flask integration.")
