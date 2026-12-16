"""
Train and compare three prompt-injection & safety classifiers on a large
multi-source corpus (~350,000+ unique prompts) combining five public Hugging Face datasets:
  1. deepset/prompt-injections
  2. xTRam1/safe-guard-prompt-injection
  3. jackhhao/jailbreak-classification
  4. jayavibhav/prompt-injection-safety
  5. jayavibhav/prompt-injection

Run from the project root:
    python train.py

Outputs:
    models/promptguard_best.joblib
    models/metrics.json
"""
from __future__ import annotations

import json
import os
import time
from typing import Any

import joblib
import numpy as np
import pandas as pd
import sklearn
from datasets import Dataset, DatasetDict, load_dataset
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.svm import LinearSVC

DATASET_SOURCES = [
    ("deepset/prompt-injections", "text", "label"),
    ("xTRam1/safe-guard-prompt-injection", "text", "label"),
    ("jackhhao/jailbreak-classification", "prompt", "type"),
    ("jayavibhav/prompt-injection-safety", "text", "label"),
    ("jayavibhav/prompt-injection", "text", "label"),
]
DATASET_LABEL = (
    "5-Dataset Merged Corpus (deepset + safe-guard + jailbreak-classification "
    "+ prompt-injection-safety + jayavibhav/prompt-injection)"
)
MODEL_DIR = "models"
MODEL_PATH = os.path.join(MODEL_DIR, "promptguard_best.joblib")
METRICS_PATH = os.path.join(MODEL_DIR, "metrics.json")
RANDOM_STATE = 42
MAX_SAVED_PREDICTIONS = 500


def normalize_label(value: Any) -> int:
    """Map safe/benign labels to 0 and injection/jailbreak/harmful labels to 1."""
    if isinstance(value, (bool, np.bool_)):
        return int(value)
    if isinstance(value, (int, np.integer, float, np.floating)):
        return 0 if int(value) == 0 else 1
    label = str(value).strip().lower()
    if label in {"0", "false", "no_injection", "benign", "safe", "normal", "negative"}:
        return 0
    if label in {
        "1",
        "2",
        "true",
        "injection",
        "jailbreak",
        "malicious",
        "harmful",
        "unsafe",
        "attack",
        "positive",
    }:
        return 1
    raise ValueError(f"Unrecognized label value: {value!r}")


def load_prompt_dataset() -> tuple[pd.DataFrame, dict[str, int]]:
    """Download and merge all five public Hugging Face datasets."""
    frames: list[pd.DataFrame] = []
    source_counts: dict[str, int] = {}

    for ds_id, text_col, label_col in DATASET_SOURCES:
        print(f"Loading Hugging Face dataset: {ds_id}", flush=True)
        loaded = load_dataset(ds_id)
        parts: list[pd.DataFrame] = []
        if isinstance(loaded, DatasetDict):
            for split in loaded.values():
                parts.append(split.to_pandas())
        elif isinstance(loaded, Dataset):
            parts.append(loaded.to_pandas())
        if not parts:
            continue
        df = pd.concat(parts, ignore_index=True)[[text_col, label_col]].rename(
            columns={text_col: "text", label_col: "raw_label"}
        )
        df["text"] = df["text"].fillna("").astype(str).str.strip()
        df = df[df["text"].ne("")].copy()
        df["label"] = df["raw_label"].map(normalize_label)
        df = df[["text", "label"]]
        source_counts[ds_id] = int(len(df))
        frames.append(df)

    data = pd.concat(frames, ignore_index=True)
    # Deduplicate exact text; if conflicting labels exist, keep the threat label (1).
    data = data.groupby("text", as_index=False)["label"].max()
    counts = data["label"].value_counts()
    print(f"Merged {len(data):,} unique prompts: {counts.to_dict()} (0=safe, 1=attack/harmful)", flush=True)
    return data, source_counts


def make_vectorizer() -> FeatureUnion:
    """Combine word and character TF-IDF features (fast & compact for deployment)."""
    return FeatureUnion(
        [
            (
                "word_tfidf",
                TfidfVectorizer(
                    analyzer="word",
                    ngram_range=(1, 2),
                    min_df=3,
                    max_features=45_000,
                    sublinear_tf=True,
                    strip_accents="unicode",
                    dtype=np.float32,
                ),
            ),
            (
                "char_tfidf",
                TfidfVectorizer(
                    analyzer="char_wb",
                    ngram_range=(3, 4),
                    min_df=5,
                    max_features=35_000,
                    sublinear_tf=True,
                    strip_accents="unicode",
                    dtype=np.float32,
                ),
            ),
        ]
    )


def build_classifiers() -> dict[str, Any]:
    return {
        "Logistic Regression (Baseline)": LogisticRegression(
            C=2.0,
            max_iter=500,
            class_weight="balanced",
            random_state=RANDOM_STATE,
        ),
        "Calibrated Linear SVM": CalibratedClassifierCV(
            estimator=LinearSVC(
                class_weight="balanced",
                random_state=RANDOM_STATE,
            ),
            method="sigmoid",
            cv=3,
        ),
        "Multinomial Naive Bayes": MultinomialNB(alpha=0.5),
    }


def main() -> None:
    data, source_counts = load_prompt_dataset()
    x_train, x_test, y_train, y_test = train_test_split(
        data["text"],
        data["label"],
        test_size=0.20,
        random_state=RANDOM_STATE,
        stratify=data["label"],
    )

    t_vec = time.perf_counter()
    vectorizer = make_vectorizer()
    X_train_vec = vectorizer.fit_transform(x_train)
    X_test_vec = vectorizer.transform(x_test)
    vec_transform_ms = ((time.perf_counter() - t_vec) / max(len(x_train) + len(x_test), 1)) * 1000
    print(f"Vectorized shape: train={X_train_vec.shape}, test={X_test_vec.shape} ({time.perf_counter() - t_vec:.1f}s)", flush=True)

    comparisons = []
    fitted_classifiers = {}
    sample_limit = min(MAX_SAVED_PREDICTIONS, len(x_test))

    for name, clf in build_classifiers().items():
        t0 = time.perf_counter()
        clf.fit(X_train_vec, y_train)
        fit_s = time.perf_counter() - t0

        start = time.perf_counter()
        predictions = clf.predict(X_test_vec)
        elapsed = time.perf_counter() - start
        average_latency_ms = vec_transform_ms + (elapsed / max(len(x_test), 1)) * 1000

        matrix = confusion_matrix(y_test, predictions, labels=[0, 1])
        tn, fp, fn, tp = matrix.ravel()
        fpr = fp / (fp + tn) if (fp + tn) else 0.0

        sample_preds = [
            {
                "text": str(text)[:300],
                "actual": int(actual),
                "predicted": int(predicted),
            }
            for text, actual, predicted in zip(
                x_test.iloc[:sample_limit].tolist(),
                y_test.iloc[:sample_limit].tolist(),
                predictions[:sample_limit].tolist(),
            )
        ]

        metrics = {
            "model": name,
            "accuracy": float(accuracy_score(y_test, predictions)),
            "precision": float(precision_score(y_test, predictions, zero_division=0)),
            "recall": float(recall_score(y_test, predictions, zero_division=0)),
            "f1": float(f1_score(y_test, predictions, zero_division=0)),
            "false_positive_rate": float(fpr),
            "average_inference_latency_ms": float(average_latency_ms),
            "confusion_matrix": matrix.tolist(),
            "test_predictions": sample_preds,
        }
        print(
            f"{name} (fit {fit_s:.1f}s): accuracy={metrics['accuracy']:.4f}, "
            f"precision={metrics['precision']:.4f}, recall={metrics['recall']:.4f}, "
            f"F1={metrics['f1']:.4f}, FPR={fpr:.4f}, "
            f"latency={average_latency_ms:.4f} ms/sample",
            flush=True,
        )
        comparisons.append(metrics)
        fitted_classifiers[name] = clf

    best = max(comparisons, key=lambda item: (item["f1"], item["accuracy"]))
    best_name = best["model"]
    best_pipeline = Pipeline(
        [("features", vectorizer), ("classifier", fitted_classifiers[best_name])]
    )
    os.makedirs(MODEL_DIR, exist_ok=True)
    joblib.dump(best_pipeline, MODEL_PATH, compress=3)

    table = [
        {
            key: value
            for key, value in row.items()
            if key not in {"confusion_matrix", "test_predictions"}
        }
        for row in comparisons
    ]
    metrics_payload = {
        "dataset": DATASET_LABEL,
        "training_environment": {"scikit_learn_version": sklearn.__version__},
        "dataset_sources": source_counts,
        "dataset_rows": int(len(data)),
        "test_rows": int(len(x_test)),
        "label_mapping": {"0": "SAFE", "1": "ATTACK"},
        "split": {"test_size": 0.20, "random_state": RANDOM_STATE, "stratified": True},
        "selection_metric": "F1-score, then accuracy",
        "best_model": best_name,
        "best_model_metrics": {
            key: value for key, value in best.items() if key != "test_predictions"
        },
        "model_comparison": table,
        "confusion_matrix": best["confusion_matrix"],
        "test_predictions": best["test_predictions"],
    }
    with open(METRICS_PATH, "w", encoding="utf-8") as file:
        json.dump(metrics_payload, file, indent=2, ensure_ascii=False)

    print(f"\nBest model: {best_name}")
    print(f"Saved model: {MODEL_PATH} ({os.path.getsize(MODEL_PATH) / (1024*1024):.2f} MB)")
    print(f"Saved evaluation: {METRICS_PATH} ({os.path.getsize(METRICS_PATH) / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
