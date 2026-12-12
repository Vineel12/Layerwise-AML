"""Risk tiers: turn two model scores + the account watchlist into the queues an AML team actually works.

Usage:
    python src/tiers.py HI-Small                      # XGBoost + GNN
    python src/tiers.py HI-Small --xgb xgboost+watchlist

Tiers (test weeks only; thresholds come from validation, the top-% cut-offs use no labels):
    High    both models flag the payment                       -> escalate now
    Medium  one model flags it, or either model ranks it in
            its top --review-pct % of scores                    -> analyst review
            (+ escalation rule: a Low payment touching a watchlisted account and ranked in the
             top --watch-pct % moves up to Medium)
    Low     everything else                                     -> cleared automatically

Needs: results/explain/<name>_scores.parquet (GNN scores + pattern labels, from explain.py)
       results/preds/<name>_<xgb>_s<seed>.parquet (from baseline.py --save-preds)
Writes: results/tiers/<name>_tiers.md and <name>_tiers.parquet (edge_id, tier)
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

TIERS = ["High", "Medium", "Low"]


def assign(t: pd.DataFrame, review_pct: float, watch_pct: float | None) -> pd.Series:
    g_rank, x_rank = t["gnn_prob"].rank(pct=True), t["xgb_prob"].rank(pct=True)
    top = np.maximum(g_rank, x_rank)  # the better of the two rankings
    high = t["gnn_flag"] & t["xgb_flag"]
    medium = ~high & (t["gnn_flag"] | t["xgb_flag"] | (top >= 1 - review_pct / 100))
    if watch_pct is not None:
        medium |= ~high & t["watchlisted"] & (top >= 1 - watch_pct / 100)
    return pd.Series(np.select([high, medium], ["High", "Medium"], "Low"), index=t.index)


def table(t: pd.DataFrame, tier: pd.Series, days: float) -> pd.DataFrame:
    rows = []
    for name in TIERS:
        m = tier == name
        rows.append({
            "tier": name, "payments": int(m.sum()), "per_day": m.sum() / days,
            "precision_%": 100 * t.loc[m, "y"].mean() if m.any() else np.nan,
            "known_pattern_%": 100 * (m & (t.grp == "patterned")).sum() / (t.grp == "patterned").sum(),
            "unknown_%": 100 * (m & (t.grp == "unpatterned")).sum() / (t.grp == "unpatterned").sum(),
        })
    out = pd.DataFrame(rows).set_index("tier")
    for c in ("payments", "per_day"):
        out[c] = out[c].map(lambda v: f"{v:,.0f}")
    for c in ("precision_%", "known_pattern_%", "unknown_%"):
        out[c] = out[c].map(lambda v: f"{v:.1f}")
    out = out.rename(columns={"payments": "Payments", "per_day": "Per day", "precision_%": "Precision %",
                              "known_pattern_%": "Known-pattern laundering %",
                              "unknown_%": "Unknown laundering %"}).rename_axis("Tier")
    return out  # pre-formatted strings, so the markdown table shows 1,000,700 rather than 1.0007e+06


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("name", help="HI-Small (the GNN test scores exist for HI-Small)")
    ap.add_argument("--xgb", default="xgboost", help="xgboost or xgboost+watchlist")
    ap.add_argument("--seed", type=int, default=0, help="XGBoost seed whose preds to use")
    ap.add_argument("--review-pct", type=float, default=1.0, help="top-%% of scores sent to review")
    ap.add_argument("--watch-pct", type=float, default=5.0, help="looser top-%% for watchlisted accounts")
    args = ap.parse_args()

    gnn = pd.read_parquet(f"results/explain/{args.name}_scores.parquet",
                          columns=["edge_id", "prob", "flagged", "y", "pattern"])
    gnn = gnn.rename(columns={"prob": "gnn_prob", "flagged": "gnn_flag"})
    xgb = pd.read_parquet(f"results/preds/{args.name}_{args.xgb}_s{args.seed}.parquet")
    xgb = xgb.rename(columns={"prob": "xgb_prob", "flagged": "xgb_flag"})
    wl = pd.read_parquet(f"data/processed/{args.name}_features.parquet",
                         columns=["edge_id", "split", "src_wl_hits", "dst_wl_hits"])
    wl = wl[wl["split"] == "test"]
    ts = pd.read_parquet(f"data/processed/{args.name}.parquet", columns=["edge_id", "timestamp", "split"])
    ts = ts[ts["split"] == "test"]
    days = (ts["timestamp"].max() - ts["timestamp"].min()).total_seconds() / 86400

    t = gnn.merge(xgb, on="edge_id").merge(wl[["edge_id", "src_wl_hits", "dst_wl_hits"]], on="edge_id")
    assert len(t) == len(gnn) == len(xgb), "GNN and XGBoost scores must cover the same test payments"
    t["watchlisted"] = (t["src_wl_hits"] > 0) | (t["dst_wl_hits"] > 0)
    t["grp"] = np.where(t["y"] == 0, "normal", np.where(t["pattern"].notna(), "patterned", "unpatterned"))

    plain = assign(t, args.review_pct, None)
    escal = assign(t, args.review_pct, args.watch_pct)
    lines = [
        f"# Risk tiers — {args.name} test weeks ({days:.1f} days, {len(t):,} payments)",
        "",
        f"GNN: full model (seed 1). XGBoost: `{args.xgb}` (seed {args.seed}). "
        f"Medium = one model flags, or top {args.review_pct:g}% of either score.",
        "Columns: share of all known-pattern / unknown laundering that lands in each tier.",
        "",
        "## Without the watchlist rule",
        "",
        table(t, plain, days).to_markdown(colalign=["left"] + ["right"] * 5),
        "",
        f"## With the watchlist rule (watchlisted + top {args.watch_pct:g}% -> Medium)",
        "",
        table(t, escal, days).to_markdown(colalign=["left"] + ["right"] * 5),
        "",
        f"Watchlisted payments: normal {100 * t.loc[t.grp == 'normal', 'watchlisted'].mean():.1f}%, "
        f"known-pattern {100 * t.loc[t.grp == 'patterned', 'watchlisted'].mean():.1f}%, "
        f"unknown {100 * t.loc[t.grp == 'unpatterned', 'watchlisted'].mean():.1f}%.",
    ]
    out = Path("results/tiers")
    out.mkdir(parents=True, exist_ok=True)
    tag = "" if args.xgb == "xgboost" else f"_{args.xgb}"
    (out / f"{args.name}_tiers{tag}.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    pd.DataFrame({"edge_id": t["edge_id"], "tier": escal}).to_parquet(
        out / f"{args.name}_tiers{tag}.parquet", index=False)
    print("\n".join(lines))


if __name__ == "__main__":
    main()
