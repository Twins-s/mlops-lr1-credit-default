"""Этап evaluate: метрики на тесте, запись metrics.json и данных для графика.

Основная метрика — ROC AUC: она не зависит от порога и устойчива к дисбалансу
классов (дефолтов около 22 %). Если ROC AUC ниже порога evaluate.min_roc_auc,
этап завершается с ошибкой: так модель хуже договорённого минимума
не попадает в сданную работу.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

from src import tracking
from src.utils import ensure_parent, get_logger, load_params, write_csv

log = get_logger("evaluate")

FEATURES = Path("data/features/test.csv")
MODEL = Path("models/model.joblib")
METRICS_OUT = Path("reports/metrics.json")
PLOT_OUT = Path("reports/plots/roc.csv")


def compute_metrics(y_true, proba, threshold: float) -> dict[str, float | int]:
    labels = (proba >= threshold).astype(int)
    return {
        "roc_auc": round(float(roc_auc_score(y_true, proba)), 4),
        "pr_auc": round(float(average_precision_score(y_true, proba)), 4),
        "f1": round(float(f1_score(y_true, labels)), 4),
        "precision": round(float(precision_score(y_true, labels, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, labels)), 4),
        "accuracy": round(float(accuracy_score(y_true, labels)), 4),
        "n_test": int(len(y_true)),
    }


def roc_points(y_true, proba, n_points: int = 101) -> pd.DataFrame:
    """Кривая ROC, прорежённая до фиксированного числа точек для dvc plots."""
    fpr, tpr, _ = roc_curve(y_true, proba)
    grid = np.linspace(0.0, 1.0, n_points)
    return pd.DataFrame({"fpr": grid, "tpr": np.interp(grid, fpr, tpr).round(4)})


def main() -> None:
    params = load_params()
    target = params["data"]["target"]
    min_auc = float(params["evaluate"]["min_roc_auc"])
    threshold = float(params["evaluate"]["threshold"])

    bundle = joblib.load(MODEL)
    model, feature_names = bundle["model"], bundle["features"]
    frame = pd.read_csv(FEATURES)
    x_test = frame[feature_names]
    y_test = frame[target]
    proba = model.predict_proba(x_test)[:, 1]

    metrics = compute_metrics(y_test, proba, threshold)
    # newline="\n": на Windows write_text иначе запишет CRLF, и хеш файла
    # в dvc.lock не совпадёт с тем же файлом в Linux (Colab, CI).
    ensure_parent(METRICS_OUT).write_text(
        json.dumps(metrics, indent=2) + "\n", encoding="utf-8", newline="\n"
    )
    write_csv(roc_points(y_test, proba), PLOT_OUT)

    tracking.log_metrics({k: v for k, v in metrics.items() if k != "n_test"})
    log.info("метрики: %s", metrics)
    if metrics["roc_auc"] < min_auc:
        log.error("ROC AUC = %.4f ниже порога %.2f", metrics["roc_auc"], min_auc)
        sys.exit(1)


if __name__ == "__main__":
    main()
