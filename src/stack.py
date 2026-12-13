"""Stack the GNN into XGBoost: learn on the validation weeks how to combine both models, judge once on test.

Run inside WSL (conda env `aml`), after
    python src/baseline.py HI-Small --seeds 0 1 2 --save-preds --no-log   # XGBoost val + test scores
    python src/score_gnn.py HI-Small --seeds 0 1 2                         # GNN val + test scores
then
    python src/stack.py HI-Small --seeds 0 1 2

Why validation, not training: both base models learned from the training weeks, so their scores there are
over-confident. Only on validation are both scores honest, so that is where the combiner learns.

With --gnn-ensemble, the GNN score is the 3-seed ensemble instead (log-odds averaged over all --seeds,
as in ensemble.py); the stack still uses GNN seed s's embedding, since embeddings of different seeds
don't line up.

Three combiners, simplest first (seed s pairs XGBoost seed s with GNN seed s):
    rankavg   average the two models' percentile ranks; nothing learned
    blend     logistic regression on the two scores (2 weights + 1 bias, learned on val)
    stack     small XGBoost on val: 42 graph features + both scores + the GNN's 25-number embedding

Cross-fitting: the val period is cut into 4 time blocks and 4 combiners are trained, each leaving one block
out. Each block is scored by the combiner that never saw it ("out-of-fold"), and the F1-best threshold on
those honest scores is used on test. Test is scored by the average of the same 4 combiners, so threshold
and scores share a scale. Test labels are used only for the final numbers.
"""
from __future__ import annotations

import argparse
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd  # import before xgboost (import-order quirk in these versions)
import xgboost as xgb
from sklearn.linear_model import LogisticRegression

from baseline import META_COLS, pick_device
from metrics import best_threshold, log_row, test_scores

PROCESSED, PREDS = Path("data/processed"), Path("results/preds")
K = 4  # time blocks in validation


def logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(p, 1e-7, 1 - 1e-7)
    return np.log(p / (1 - p))


def gnn_ensemble(name: str, seeds: list[int]) -> pd.DataFrame:
    """Per edge: the GNN seeds' log-odds averaged, turned back into a probability."""
    parts = [pd.read_parquet(PREDS / f"{name}_gnn_s{s}.parquet", columns=["edge_id", "prob"]).set_index("edge_id")
             ["prob"] for s in seeds]
    z = pd.concat(parts, axis=1, join="inner", keys=[f"s{s}" for s in seeds])
    assert len(z) == len(parts[0]), "seeds scored different edges"
    mean_logit = np.mean([logit(z[c].to_numpy()) for c in z.columns], axis=0)
    return pd.DataFrame({"edge_id": z.index, "gnn_prob": 1 / (1 + np.exp(-mean_logit))})


def load_seed(name: str, seed: int, feats: pd.DataFrame, ens: pd.DataFrame | None = None,
              xgb_model: str = "xgboost") -> dict[str, pd.DataFrame]:
    gnn = pd.read_parquet(PREDS / f"{name}_gnn_s{seed}.parquet").rename(columns={"prob": "gnn_prob"})
    if ens is not None:  # swap this seed's GNN score for the ensemble's, keep its embedding
        gnn = gnn.drop(columns="gnn_prob").merge(ens, on="edge_id")
    out = {}
    for s, suffix in (("val", "_val"), ("test", "")):
        x = pd.read_parquet(PREDS / f"{name}_{xgb_model}_s{seed}{suffix}.parquet", columns=["edge_id", "prob"])
        x = x.rename(columns={"prob": "xgb_prob"})
        d = feats[feats["split"] == s].merge(x, on="edge_id").merge(
            gnn[gnn["split"] == s].drop(columns="split"), on="edge_id")
        assert len(d) == (feats["split"] == s).sum(), f"{s}: some transactions are missing a score"
        d["xgb_logit"], d["gnn_logit"] = logit(d["xgb_prob"].to_numpy()), logit(d["gnn_prob"].to_numpy())
        out[s] = d.sort_values("timestamp", kind="stable").reset_index(drop=True)
    return out


# ---------------- combiners: fit on one frame, score another ----------------

def fit_blend(tr: pd.DataFrame):
    lr = LogisticRegression(C=1.0, max_iter=1000).fit(tr[["xgb_logit", "gnn_logit"]], tr["is_laundering"])
    return lambda d: lr.predict_proba(d[["xgb_logit", "gnn_logit"]])[:, 1], lr


def fit_stack(tr: pd.DataFrame, cols: list[str], seed: int, device: str, held: pd.DataFrame):
    y = tr["is_laundering"].to_numpy()
    params = {"objective": "binary:logistic", "eval_metric": "aucpr", "tree_method": "hist", "device": device,
              "max_depth": 4, "eta": 0.05, "subsample": 0.8, "colsample_bytree": 0.8, "min_child_weight": 5,
              "scale_pos_weight": float(np.sqrt((y == 0).sum() / y.sum())), "seed": seed}
    dtr, dh = xgb.DMatrix(tr[cols], label=y), xgb.DMatrix(held[cols], label=held["is_laundering"])
    # stop adding trees when the held-out block stops improving
    b = xgb.train(params, dtr, 1000, evals=[(dh, "held")], early_stopping_rounds=50, verbose_eval=False)
    n = b.best_iteration + 1
    return (lambda d: b.predict(xgb.DMatrix(d[cols]), iteration_range=(0, n))), n


def cross_fit(val: pd.DataFrame, test: pd.DataFrame, method: str, cols: list[str], seed: int, device: str):
    """Train one combiner per held-out time block. Each block's val scores come from the combiner that never
    saw it (honest scores for the threshold); test is scored by the average of the same K combiners, so the
    threshold and the test scores come from the same models and sit on the same scale."""
    blocks = np.array_split(np.arange(len(val)), K)  # val is sorted by time -> contiguous time blocks
    oof, p_test, notes = np.zeros(len(val)), np.zeros(len(test)), []
    for b in blocks:
        tr, ho = val.drop(index=b), val.iloc[b]
        if method == "blend":
            f, lr = fit_blend(tr)
            notes.append(lr.coef_[0])
        else:
            f, n = fit_stack(tr, cols, seed, device, held=ho)
            notes.append(n)
        oof[b] = f(ho)
        p_test += f(test) / K
    if method == "blend":
        w = np.mean(notes, axis=0)
        note = f"w_xgb={w[0]:.2f},w_gnn={w[1]:.2f}"
    else:
        note = f"depth=4,trees={int(np.mean(notes))},cols={len(cols)}"
    return oof, p_test, note


def rank_avg(d: pd.DataFrame) -> np.ndarray:
    return (d["xgb_prob"].rank(pct=True) + d["gnn_prob"].rank(pct=True)).to_numpy() / 2


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("name")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--no-log", action="store_true")
    ap.add_argument("--xgb", default="xgboost", help="which saved XGBoost scores to combine, e.g. xgboost+flow")
    ap.add_argument("--gnn-ensemble", action="store_true", help="use the all-seeds GNN ensemble as the GNN score")
    args = ap.parse_args()
    ens = gnn_ensemble(args.name, args.seeds) if args.gnn_ensemble else None
    gtag = "gnnens" if args.gnn_ensemble else "gnn"
    xtag = args.xgb.replace("xgboost", "xgb")

    feats = pd.read_parquet(PROCESSED / f"{args.name}_features.parquet")
    feats = feats[feats["split"].isin(["val", "test"])]
    graph_cols = [c for c in feats.columns if c not in META_COLS and "_wl_" not in c and not c.startswith("flow_")]
    ts = pd.read_parquet(PROCESSED / f"{args.name}.parquet", columns=["edge_id", "timestamp"])
    feats = feats.merge(ts, on="edge_id")
    device = pick_device()
    print(f"{args.name}: {len(graph_cols)} graph features | device={device}")

    results = []
    for seed in args.seeds:
        d = load_seed(args.name, seed, feats, ens, args.xgb)
        val, test = d["val"], d["test"]
        y_val, y_test = val["is_laundering"].to_numpy(), test["is_laundering"].to_numpy()
        emb_cols = [c for c in val.columns if c.startswith("emb_")]
        stack_cols = graph_cols + ["xgb_logit", "gnn_logit"] + emb_cols

        scored = {}  # method -> (honest val scores for the threshold, test scores, note)
        for base in ("xgb", "gnn"):
            scored[base] = (val[f"{base}_prob"].to_numpy(), test[f"{base}_prob"].to_numpy(), "")
        scored["rankavg"] = (rank_avg(val), rank_avg(test), "")
        scored["blend"] = cross_fit(val, test, "blend", [], seed, device)
        scored["stack"] = cross_fit(val, test, "stack", stack_cols, seed, device)

        for method, (p_val, p_test, note) in scored.items():
            thr, val_f1 = best_threshold(y_val, p_val)
            row = {"time": datetime.now().isoformat(timespec="seconds"), "dataset": args.name,
                   "model": {"xgb": args.xgb, "gnn": "gin+rmp+ports+emlps+ego"}.get(method, f"{method}({xtag}+{gtag})"),
                   "flags": note, "seed": seed, "best_iter": "", "threshold": round(thr, 4),
                   "val_f1": round(val_f1 * 100, 2), **test_scores(y_test, p_test, thr)}
            results.append({"method": method, **row})
            if method not in ("xgb", "gnn") and not args.no_log:
                log_row(row)
            print(f"seed {seed} {method:<8} val F1 {row['val_f1']:6.2f} | test F1 {row['test_f1']:6.2f} "
                  f"(P {row['test_precision']} / R {row['test_recall']}) | PR-AUC {row['test_pr_auc']} {note}",
                  flush=True)

    r = pd.DataFrame(results)
    summary = r.groupby("method", sort=False)[["test_f1", "test_pr_auc"]].agg(["mean", "std"]).round(1)
    print("\nmean / std over seeds (the xgb and gnn rows are recomputed here with their own val thresholds):")
    print(summary.to_string())


if __name__ == "__main__":
    main()
