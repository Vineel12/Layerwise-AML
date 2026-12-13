"""Average several GNN seeds' scores into one ensemble score (no retraining).

Run inside WSL (conda env `aml`), after score_gnn.py has written the per-seed scores:
    python src/ensemble.py HI-Small
    python src/ensemble.py HI-Small-ibm

Each seed's GNN makes different random mistakes. Averaging their scores cancels part of that noise.
Two ways to average:
    mean_prob   plain average of the laundering probabilities
    mean_logit  average of the log-odds, which lets a very confident model count for more
The threshold is tuned on validation for the averaged score, as for every other model.
It scores every subset of 2+ seeds, so the pairs show how much the result depends on which seeds you pick.

Reads:  results/preds/<name>_gnn_s<seed>.parquet
Logs:   one row per (method, seed subset) to results/metrics.csv, model "gnn-ens(<method>)"
"""
from __future__ import annotations

import argparse
from datetime import datetime
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

from metrics import best_threshold, log_row, test_scores

PREDS = Path("results/preds")
PROCESSED = Path("data/processed")


def logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(p, 1e-7, 1 - 1e-7)
    return np.log(p / (1 - p))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("name")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--no-log", action="store_true")
    args = ap.parse_args()

    labels = pd.read_parquet(PROCESSED / f"{args.name}.parquet", columns=["edge_id", "is_laundering"])
    probs = {}  # (split, seed) -> probability array, all aligned to the same edge order
    order = {}
    for seed in args.seeds:
        g = pd.read_parquet(PREDS / f"{args.name}_gnn_s{seed}.parquet", columns=["edge_id", "split", "prob"])
        for s in ("val", "test"):
            d = g[g["split"] == s].sort_values("edge_id")
            if s not in order:
                order[s] = d.merge(labels, on="edge_id")
            assert (d["edge_id"].to_numpy() == order[s]["edge_id"].to_numpy()).all(), "seeds scored different edges"
            probs[(s, seed)] = d["prob"].to_numpy()
    y = {s: order[s]["is_laundering"].to_numpy() for s in ("val", "test")}

    def evaluate(p_val, p_test):
        thr, val_f1 = best_threshold(y["val"], p_val)
        return thr, val_f1, test_scores(y["test"], p_test, thr)

    print(f"{args.name}: val {len(y['val']):,} edges, test {len(y['test']):,} edges")
    for seed in args.seeds:  # single seeds first, as the reference
        thr, vf, t = evaluate(probs[("val", seed)], probs[("test", seed)])
        print(f"single seed {seed}          val F1 {vf * 100:6.2f} | test F1 {t['test_f1']:6.2f} | PR-AUC {t['test_pr_auc']}")

    for k in range(2, len(args.seeds) + 1):
        for subset in combinations(args.seeds, k):
            for method in ("mean_prob", "mean_logit"):
                f = (lambda p: p) if method == "mean_prob" else logit
                p_val = np.mean([f(probs[("val", s)]) for s in subset], axis=0)
                p_test = np.mean([f(probs[("test", s)]) for s in subset], axis=0)
                thr, vf, t = evaluate(p_val, p_test)
                tag = "+".join(map(str, subset))
                print(f"ens {method:<10} {tag:<6} val F1 {vf * 100:6.2f} | test F1 {t['test_f1']:6.2f} "
                      f"(P {t['test_precision']} / R {t['test_recall']}) | PR-AUC {t['test_pr_auc']}", flush=True)
                if not args.no_log:
                    log_row({"time": datetime.now().isoformat(timespec="seconds"), "dataset": args.name,
                             "model": f"gnn-ens({method})", "flags": f"seeds={tag}", "seed": tag, "best_iter": "",
                             "threshold": round(thr, 4), "val_f1": round(vf * 100, 2), **t})


if __name__ == "__main__":
    main()
