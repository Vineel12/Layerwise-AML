"""Shared evaluation helpers: threshold tuning, minority-class metrics, results/metrics.csv logging."""
from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
from sklearn.metrics import average_precision_score, f1_score, precision_recall_curve, precision_score, recall_score

METRICS = Path("results/metrics.csv")


def best_threshold(y: np.ndarray, p: np.ndarray) -> tuple[float, float]:
    """Pick the probability cut-off that maximises F1 on validation. Returns (threshold, F1)."""
    prec, rec, thr = precision_recall_curve(y, p)
    f1 = 2 * prec[:-1] * rec[:-1] / np.maximum(prec[:-1] + rec[:-1], 1e-12)
    i = int(np.argmax(f1))
    return float(thr[i]), float(f1[i])


def test_scores(y: np.ndarray, p: np.ndarray, thr: float) -> dict[str, float]:
    """Minority-class metrics (in %) at a fixed threshold, plus threshold-free PR-AUC."""
    pred = (p >= thr).astype(int)
    return {
        "test_f1": round(f1_score(y, pred) * 100, 2),
        "test_precision": round(precision_score(y, pred, zero_division=0) * 100, 2),
        "test_recall": round(recall_score(y, pred) * 100, 2),
        "test_pr_auc": round(average_precision_score(y, p) * 100, 2),
    }


def log_row(row: dict) -> None:
    METRICS.parent.mkdir(parents=True, exist_ok=True)
    new = not METRICS.exists()
    with METRICS.open("a", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(row))
        if new:
            w.writeheader()
        w.writerow(row)
