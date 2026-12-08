"""Step 2b: XGBoost on the graph features, threshold tuned on validation, minority-class F1 on test.

Usage:
    python src/baseline.py HI-Small --seeds 0 1 2
    python src/baseline.py LI-Small --seeds 0 1 2

Appends one row per seed to results/metrics.csv.
"""
from __future__ import annotations

import argparse
import csv
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd  # must be imported before xgboost (import-order quirk in these versions)
from sklearn.metrics import average_precision_score, f1_score, precision_recall_curve, precision_score, recall_score
import xgboost as xgb

PROCESSED = Path("data/processed")
METRICS = Path("results/metrics.csv")
META_COLS = ["edge_id", "split", "is_laundering"]
# Per-row features only: what a classic "one transaction at a time" fraud model would see.
EDGE_ONLY = ["log_amount_paid", "log_amount_received", "pay_currency", "recv_currency", "currency_switch",
             "payment_format", "self_loop", "same_bank", "hour", "round_amount"]


def best_threshold(y: np.ndarray, p: np.ndarray) -> tuple[float, float]:
    """Pick the probability cut-off that maximises F1 on validation."""
    prec, rec, thr = precision_recall_curve(y, p)
    f1 = 2 * prec[:-1] * rec[:-1] / np.maximum(prec[:-1] + rec[:-1], 1e-12)
    i = int(np.argmax(f1))
    return float(thr[i]), float(f1[i])


def pick_device() -> str:
    try:
        xgb.train({"device": "cuda", "tree_method": "hist"},
                  xgb.DMatrix(np.random.rand(50, 2), label=np.random.randint(0, 2, 50)), 1)
        return "cuda"
    except xgb.core.XGBoostError:
        return "cpu"


def log_row(row: dict) -> None:
    METRICS.parent.mkdir(parents=True, exist_ok=True)
    new = not METRICS.exists()
    with METRICS.open("a", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(row))
        if new:
            w.writeheader()
        w.writerow(row)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("name", help="HI-Small or LI-Small")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0])
    ap.add_argument("--pos-weight", type=float, default=None,
                    help="weight on laundering rows; default sqrt(negatives/positives)")
    ap.add_argument("--max-depth", type=int, default=8)
    ap.add_argument("--lr", type=float, default=0.05)
    ap.add_argument("--rounds", type=int, default=2000)
    ap.add_argument("--edge-only", action="store_true",
                    help="control run: drop all graph features, keep only the transaction's own attributes")
    args = ap.parse_args()

    df = pd.read_parquet(PROCESSED / f"{args.name}_features.parquet")
    feat_cols = EDGE_ONLY if args.edge_only else [c for c in df.columns if c not in META_COLS]
    parts = {s: df[df["split"] == s] for s in ["train", "val", "test"]}
    y = {s: parts[s]["is_laundering"].to_numpy() for s in parts}
    dm = {s: xgb.DMatrix(parts[s][feat_cols], label=y[s], feature_names=feat_cols) for s in parts}
    del df, parts

    pos_weight = args.pos_weight or float(np.sqrt((y["train"] == 0).sum() / y["train"].sum()))
    device = pick_device()
    print(f"{args.name}: {len(feat_cols)} features | device={device} | pos_weight={pos_weight:.1f}")

    for seed in args.seeds:
        t0 = time.time()
        params = {
            "objective": "binary:logistic", "eval_metric": "aucpr", "tree_method": "hist",
            "device": device, "max_depth": args.max_depth, "eta": args.lr,
            "subsample": 0.8, "colsample_bytree": 0.8, "min_child_weight": 5,
            "scale_pos_weight": pos_weight, "seed": seed,
        }
        booster = xgb.train(params, dm["train"], num_boost_round=args.rounds,
                            evals=[(dm["val"], "val")], early_stopping_rounds=100, verbose_eval=False)
        it = (0, booster.best_iteration + 1)
        p_val = booster.predict(dm["val"], iteration_range=it)
        p_test = booster.predict(dm["test"], iteration_range=it)
        thr, val_f1 = best_threshold(y["val"], p_val)
        pred = (p_test >= thr).astype(int)
        row = {
            "time": datetime.now().isoformat(timespec="seconds"), "dataset": args.name, "model": "xgboost-edge-only" if args.edge_only else "xgboost",
            "flags": f"depth={args.max_depth},lr={args.lr},pos_w={pos_weight:.1f}", "seed": seed,
            "best_iter": booster.best_iteration, "threshold": round(thr, 4),
            "val_f1": round(val_f1 * 100, 2),
            "test_f1": round(f1_score(y["test"], pred) * 100, 2),
            "test_precision": round(precision_score(y["test"], pred, zero_division=0) * 100, 2),
            "test_recall": round(recall_score(y["test"], pred) * 100, 2),
            "test_pr_auc": round(average_precision_score(y["test"], p_test) * 100, 2),
        }
        log_row(row)
        print(f"seed {seed}: val F1 {row['val_f1']} | test F1 {row['test_f1']} "
              f"(P {row['test_precision']} / R {row['test_recall']}) | PR-AUC {row['test_pr_auc']} "
              f"| {booster.best_iteration} trees | {time.time() - t0:.0f}s")

    # Which features the last model leaned on most (gain = how much each split on it improved the loss)
    gain = pd.Series(booster.get_score(importance_type="gain")).sort_values(ascending=False)
    print("\ntop 10 features by gain:\n" + (gain.head(10) / gain.sum()).round(3).to_string())


if __name__ == "__main__":
    main()
