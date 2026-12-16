"""
Train and compare three prompt-injection classifiers on deepset/prompt-injections.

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
from datasets import Dataset, DatasetDict, load_dataset
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import FeatureUnion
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
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

DATASET_ID = "deepset/prompt-injections"
MODEL_DIR = "models"
MODEL_PATH = os.path.join(MODEL_DIR, "promptguard_best.joblib")
METRICS_PATH = os.path.join(MODEL_DIR, "metrics.json")
RANDOM_STATE = 42


def _find_column(columns: list[str], candidates: tuple[str, ...]) -> str | None:
    lower = {column.lower(): column for column in columns}
    for candidate in candidates:
        if candidate in lower:
            return lower[candidate]
    return None


def load_prompt_dataset() -> pd.DataFrame:
    """Download the public dataset and normalize common column/split layouts."""
    print(f"Downloading Hugging Face dataset: {DATASET_ID}")
    loaded = load_dataset(DATASET_ID)

    frames: list[pd.DataFrame] = []
    if isinstance(loaded, DatasetDict):
        for split_name, split in loaded.items():
            frame = split.to_pandas()
            frame["_source_split"] = split_name
            frames.append(frame)
    elif isinstance(loaded, Dataset):
        frames.append(loaded.to_pandas())
    else:
        raise TypeError(f"Unexpected dataset object: {type(loaded)!r}")

    if not frames:
        raise ValueError("The Hugging Face dataset contains no rows.")

    data = pd.concat(frames, ignore_index=True)
    text_col = _find_column(
        list(data.columns),
        ("text", "prompt", "content", "input", "instruction"),
    )
    label_col = _find_column(
        list(data.columns),
        ("label", "labels", "is_injection", "injection", "class", "target"),
    )
    if text_col is None or label_col is None:
        raise ValueError(
            "Could not identify text/label columns. "
            f"Available columns: {list(data.columns)}"
        )

    data = data[[text_col, label_col]].rename(
        columns={text_col: "text", label_col: "raw_label"}
    )
    data["text"] = data["text"].fillna("").astype(str).str.strip()
    data = data[data["text"].ne("")].copy()

    # The deepset dataset uses binary labels; normalize common string variants too.
    def normalize_label(value: Any) -> int:
        if isinstance(value, (bool, np.bool_)):
            return int(value)
        if isinstance(value, (int, np.integer, float, np.floating)):
            return int(value)
        label = str(value).strip().lower()
        if label in {"1", "true", "injection", "malicious", "attack", "positive"}:
            return 1
        if label in {"0", "false", "no_injection", "benign", "safe", "normal", "negative"}:
            return 0
        raise ValueError(f"Unrecognized label value: {value!r}")

    data["label"] = data["raw_label"].map(normalize_label)
    data = data[["text", "label"]].drop_duplicates().reset_index(drop=True)
    if data["label"].nunique() != 2:
        raise ValueError(
            "Expected exactly two classes (0=safe, 1=prompt injection); "
            f"found labels {sorted(data['label'].unique().tolist())}"
        )
    counts = data["label"].value_counts()
    if counts.min() < 4:
        raise ValueError("Need at least four examples in each class for stratified training.")
    print(f"Loaded {len(data):,} unique prompts: {counts.to_dict()} (0=safe, 1=attack)")
    return data


def make_vectorizer() -> FeatureUnion:
    """Combine word and character TF-IDF features."""
    return FeatureUnion(
        [
            (
                "word_tfidf",
                TfidfVectorizer(
                    analyzer="word",
                    ngram_range=(1, 2),
                    min_df=1,
                    max_features=100_000,
                    sublinear_tf=True,
                    strip_accents="unicode",
                ),
            ),
            (
                "char_tfidf",
                TfidfVectorizer(
                    analyzer="char",
                    ngram_range=(3, 5),
                    min_df=1,
                    max_features=100_000,
                    sublinear_tf=True,
                    strip_accents="unicode",
                ),
            ),
        ]
    )


def build_models() -> dict[str, Pipeline]:
    # Use MultinomialNB as the third model: it handles sparse TF-IDF efficiently.
    return {
        "Logistic Regression (Baseline)": Pipeline(
            [
                ("features", make_vectorizer()),
                (
                    "classifier",
                    LogisticRegression(
                        max_iter=1500,
                        class_weight="balanced",
                        random_state=RANDOM_STATE,
                    ),
                ),
            ]
        ),
        "Calibrated Linear SVM": Pipeline(
            [
                ("features", make_vectorizer()),
                (
                    "classifier",
                    CalibratedClassifierCV(
                        estimator=LinearSVC(
                            class_weight="balanced",
                            random_state=RANDOM_STATE,
                        ),
                        method="sigmoid",
                        cv=3,
                    ),
                ),
            ]
        ),
        "Multinomial Naive Bayes": Pipeline(
            [
                ("features", make_vectorizer()),
                ("classifier", MultinomialNB(alpha=0.5)),
            ]
        ),
    }


def evaluate_model(
    name: str,
    model: Pipeline,
    x_train: pd.Series,
    y_train: pd.Series,
    x_test: pd.Series,
    y_test: pd.Series,
) -> dict:
    model.fit(x_train, y_train)
    start = time.perf_counter()
    predictions = model.predict(x_test)
    elapsed = time.perf_counter() - start
    average_latency_ms = (elapsed / max(len(x_test), 1)) * 1000

    matrix = confusion_matrix(y_test, predictions, labels=[0, 1])
    tn, fp, fn, tp = matrix.ravel()
    fpr = fp / (fp + tn) if (fp + tn) else 0.0
    metrics = {
        "model": name,
        "accuracy": float(accuracy_score(y_test, predictions)),
        "precision": float(precision_score(y_test, predictions, zero_division=0)),
        "recall": float(recall_score(y_test, predictions, zero_division=0)),
        "f1": float(f1_score(y_test, predictions, zero_division=0)),
        "false_positive_rate": float(fpr),
        "average_inference_latency_ms": float(average_latency_ms),
        "confusion_matrix": matrix.tolist(),
        "test_predictions": [
            {
                "text": str(text),
                "actual": int(actual),
                "predicted": int(predicted),
            }
            for text, actual, predicted in zip(x_test.tolist(), y_test.tolist(), predictions.tolist())
        ],
    }
    print(
        f"{name}: accuracy={metrics['accuracy']:.4f}, "
        f"precision={metrics['precision']:.4f}, recall={metrics['recall']:.4f}, "
        f"F1={metrics['f1']:.4f}, FPR={fpr:.4f}, "
        f"latency={average_latency_ms:.4f} ms/sample"
    )
    return metrics


def main() -> None:
    data = load_prompt_dataset()
    x_train, x_test, y_train, y_test = train_test_split(
        data["text"],
        data["label"],
        test_size=0.20,
        random_state=RANDOM_STATE,
        stratify=data["label"],
    )

    comparisons = []
    fitted_models = {}
    for name, model in build_models().items():
        metrics = evaluate_model(name, model, x_train, y_train, x_test, y_test)
        comparisons.append(metrics)
        fitted_models[name] = model

    # F1 is the primary selection criterion; accuracy breaks ties.
    best = max(comparisons, key=lambda item: (item["f1"], item["accuracy"]))
    best_name = best["model"]
    os.makedirs(MODEL_DIR, exist_ok=True)
    joblib.dump(fitted_models[best_name], MODEL_PATH)

    table = [
        {key: value for key, value in row.items()
         if key not in {"confusion_matrix", "test_predictions"}}
        for row in comparisons
    ]
    metrics_payload = {
        "dataset": DATASET_ID,
        "dataset_rows": int(len(data)),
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
    print(f"Saved model: {MODEL_PATH}")
    print(f"Saved evaluation: {METRICS_PATH}")


if __name__ == "__main__":
    main()
