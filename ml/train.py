from pathlib import Path
import json
from datetime import datetime, timezone
import numpy as np
import pandas as pd
import joblib

from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score, roc_auc_score,
    average_precision_score, confusion_matrix, roc_curve, precision_recall_curve
)

from ml.data import FEATURES, validate_dataset, synthetic_demo_dataset

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "diabetes.csv"
MODEL_DIR = ROOT / "models"
MODEL_PATH = MODEL_DIR / "dialens_model.joblib"
METRICS_PATH = MODEL_DIR / "model_metrics.json"

def _pipeline(model, scale=False):
    steps = [("imputer", SimpleImputer(strategy="median"))]
    if scale:
        steps.append(("scaler", StandardScaler()))
    steps.append(("model", model))
    return Pipeline(steps)

def _specificity(y_true, y_pred):
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()
    return float(tn / (tn + fp)) if (tn + fp) else 0.0

def _metrics(y_true, pred, prob):
    return {
        "accuracy": float(accuracy_score(y_true, pred)),
        "precision": float(precision_score(y_true, pred, zero_division=0)),
        "recall_sensitivity": float(recall_score(y_true, pred, zero_division=0)),
        "specificity": _specificity(y_true, pred),
        "f1": float(f1_score(y_true, pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, prob)) if len(set(y_true)) == 2 else None,
        "pr_auc": float(average_precision_score(y_true, prob)) if len(set(y_true)) == 2 else None,
        "confusion_matrix": confusion_matrix(y_true, pred, labels=[0, 1]).tolist()
    }

def train(data_path=None, use_demo_if_missing=True):
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    data_path = Path(data_path) if data_path else DATA_PATH
    demo_mode = not data_path.exists()
    if demo_mode:
        if not use_demo_if_missing:
            raise FileNotFoundError(f"Dataset not found: {data_path}")
        df = synthetic_demo_dataset()
        data_report = {"rows": len(df), "features": 8, "positive_count": int(df.Outcome.sum()),
                       "negative_count": int((df.Outcome == 0).sum()), "missing_cells": 0,
                       "target_column": "Outcome", "dataset_note": "Synthetic demo data. Metrics are not medically meaningful."}
    else:
        raw = pd.read_csv(data_path)
        df, data_report = validate_dataset(raw)

    X = df[FEATURES].copy()
    y = df["Outcome"].astype(int)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.22, random_state=42, stratify=y
    )

    candidates = {
        "Logistic Regression": _pipeline(LogisticRegression(max_iter=2000, class_weight="balanced"), scale=True),
        "Decision Tree": _pipeline(DecisionTreeClassifier(max_depth=4, min_samples_leaf=8, class_weight="balanced", random_state=42)),
        "Random Forest": _pipeline(RandomForestClassifier(n_estimators=300, min_samples_leaf=3, class_weight="balanced", random_state=42)),
        "Gradient Boosting": _pipeline(GradientBoostingClassifier(random_state=42))
    }

    results = {}
    fitted = {}
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    for name, pipe in candidates.items():
        pipe.fit(X_train, y_train)
        fitted[name] = pipe
        pred = pipe.predict(X_test)
        prob = pipe.predict_proba(X_test)[:, 1]
        item = _metrics(y_test, pred, prob)
        try:
            scores = cross_val_score(pipe, X_train, y_train, cv=cv, scoring="roc_auc")
            item["cv_roc_auc_mean"] = float(np.mean(scores))
            item["cv_roc_auc_std"] = float(np.std(scores))
        except Exception:
            item["cv_roc_auc_mean"] = None
            item["cv_roc_auc_std"] = None
        results[name] = item

    # Selection is based on cross-validation ROC-AUC, with deterministic fallback.
    valid = [(name, v["cv_roc_auc_mean"]) for name, v in results.items() if v["cv_roc_auc_mean"] is not None]
    selected = max(valid, key=lambda item: item[1])[0] if valid else "Logistic Regression"
    best = fitted[selected]
    test_pred = best.predict(X_test)
    test_prob = best.predict_proba(X_test)[:, 1]

    # Store a compact test sample for plots/explanation. Do not store user health data.
    metrics = {
        "project": "DiaLens",
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
        "selected_model": selected,
        "demo_mode": bool(demo_mode),
        "dataset_source": "Synthetic demonstration data" if demo_mode else str(data_path.name),
        "dataset": data_report,
        "models": results,
        "selected_test_metrics": _metrics(y_test, test_pred, test_prob),
        "feature_names": FEATURES,
        "test": {
            "y_true": y_test.astype(int).tolist(),
            "y_pred": test_pred.astype(int).tolist(),
            "y_prob": test_prob.astype(float).tolist()
        },
        "threshold": 0.5,
        "limitations": [
            "Educational prototype only; not for diagnosis or treatment decisions.",
            "Probability outputs are not established real-world disease probabilities.",
            "Dataset population and collection limitations may limit generalization.",
            "Synthetic demo mode metrics are not medically meaningful."
        ]
    }
    artifact = {
        "pipeline": best,
        "model_name": selected,
        "feature_names": FEATURES,
        "demo_mode": demo_mode,
        "trained_at_utc": metrics["trained_at_utc"]
    }
    joblib.dump(artifact, MODEL_PATH)
    METRICS_PATH.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return metrics

def ensure_model(force=False):
    if force or not MODEL_PATH.exists() or not METRICS_PATH.exists():
        return train()
    return json.loads(METRICS_PATH.read_text(encoding="utf-8"))

if __name__ == "__main__":
    print(json.dumps(train(), indent=2))
