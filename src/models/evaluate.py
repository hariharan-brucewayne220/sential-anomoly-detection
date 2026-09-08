"""
Evaluation script for The Sentinel MLOps System.

Scores the trained Isolation Forest against the NAB ground-truth failure
windows and reports ROC-AUC, precision, recall and F1 — the numbers quoted in
README.md ("Model Performance"). Run it after training to confirm the shipped
model still reproduces them.
"""

import json
import logging
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import (
    confusion_matrix,
    precision_recall_fscore_support,
    roc_auc_score,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

PROCESSED_DATA_PATH = Path("data/processed/machine_temperature_processed.csv")
MODEL_DIR = Path("models")
REPORTS_DIR = Path("reports")
FEATURE_COLS = ["value", "value_rolling_mean", "value_rolling_std", "value_diff"]

# The 4 known real machine-failure windows for
# realKnownCause/machine_temperature_system_failure.csv, copied from NAB's
# labels/combined_windows.json so evaluation stays offline and reproducible.
# Source: https://github.com/numenta/NAB/blob/master/labels/combined_windows.json
ANOMALY_WINDOWS = [
    ("2013-12-10 06:25:00", "2013-12-12 05:35:00"),
    ("2013-12-15 17:50:00", "2013-12-17 17:00:00"),
    ("2014-01-27 14:20:00", "2014-01-29 13:30:00"),
    ("2014-02-07 14:55:00", "2014-02-09 14:05:00"),
]


def label_anomalies(df: pd.DataFrame) -> np.ndarray:
    """Mark rows falling inside a NAB failure window as ground-truth anomalies."""
    labels = np.zeros(len(df), dtype=int)
    for start, end in ANOMALY_WINDOWS:
        in_window = (df["timestamp"] >= pd.Timestamp(start)) & (
            df["timestamp"] <= pd.Timestamp(end)
        )
        labels |= in_window.to_numpy().astype(int)
    return labels


def evaluate(
    data_path: Path = PROCESSED_DATA_PATH, model_dir: Path = MODEL_DIR
) -> dict:
    """Score the persisted model against NAB labels and return a metrics dict."""
    df = pd.read_csv(data_path, parse_dates=["timestamp"])
    model = joblib.load(model_dir / "isolation_forest.joblib")
    scaler = joblib.load(model_dir / "scaler.joblib")

    y_true = label_anomalies(df)
    X_scaled = scaler.transform(df[FEATURE_COLS].values)

    # score_samples is higher for normal points, so negate it to rank anomalies.
    scores = -model.score_samples(X_scaled)
    y_pred = (model.predict(X_scaled) == -1).astype(int)

    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average="binary", zero_division=0
    )
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()

    metrics = {
        "roc_auc": round(float(roc_auc_score(y_true, scores)), 4),
        "precision": round(float(precision), 4),
        "recall": round(float(recall), 4),
        "f1": round(float(f1), 4),
        "true_positives": int(tp),
        "false_positives": int(fp),
        "false_negatives": int(fn),
        "true_negatives": int(tn),
        "n_labelled_anomalies": int(y_true.sum()),
        "n_predicted_anomalies": int(y_pred.sum()),
        "n_samples": len(df),
    }
    return metrics


def run() -> dict:
    """Full evaluation pipeline: score → log → persist."""
    metrics = evaluate()

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    output_path = REPORTS_DIR / "evaluation.json"
    output_path.write_text(json.dumps(metrics, indent=2))

    logger.info(
        f"ROC-AUC {metrics['roc_auc']:.4f} | "
        f"precision {metrics['precision']:.1%} | "
        f"recall {metrics['recall']:.1%} | "
        f"F1 {metrics['f1']:.1%}"
    )
    logger.info(f"Evaluation metrics saved to {output_path}")
    return metrics


if __name__ == "__main__":
    run()
