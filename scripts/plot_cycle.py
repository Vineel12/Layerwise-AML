"""Draw one laundering cycle from the test weeks that the GNN flagged hop by hop (README figure).

Usage (WSL, after src/explain.py):
    python scripts/plot_cycle.py                # picks the largest fully flagged, closed CYCLE attempt
    python scripts/plot_cycle.py --attempt 292

Writes docs/cycle.png.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # no screen needed
import matplotlib.pyplot as plt
import networkx as nx
import pandas as pd

RED, GREY = "#c0392b", "#7f8c8d"


def closed_cycle(e: pd.DataFrame) -> bool:
    """True if the payments form one loop: every account sends once and receives once."""
    return (sorted(e["src"]) == sorted(e["dst"])) and e["src"].is_unique


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--attempt", type=float, default=None)
    ap.add_argument("--out", default="docs/cycle.png")
    args = ap.parse_args()

    s = pd.read_parquet("results/explain/HI-Small_scores.parquet")
    tx = pd.read_parquet("data/processed/HI-Small.parquet",
                         columns=["edge_id", "timestamp", "src", "dst", "amount_paid", "payment_currency",
                                  "payment_format", "from_bank"])
    cyc = s[s["pattern"] == "CYCLE"].merge(tx, on="edge_id")
    if args.attempt is None:
        ok = [a for a, e in cyc.groupby("attempt") if e["flagged"].all() and closed_cycle(e)]
        if not ok:
            raise SystemExit("no fully flagged closed cycle found")
        args.attempt = max(ok, key=lambda a: (cyc["attempt"] == a).sum())
    e = cyc[cyc["attempt"] == args.attempt].sort_values("timestamp").reset_index(drop=True)

    # Name accounts A, B, C... in the order money reaches them, starting from the first sender
    order = [e.loc[0, "src"]]
    nxt = dict(zip(e["src"], e["dst"]))
    while nxt.get(order[-1]) not in (None, order[0]):
        order.append(nxt[order[-1]])
    order += [n for n in pd.unique(e[["src", "dst"]].values.ravel()) if n not in order]
    name = {n: chr(ord("A") + i) for i, n in enumerate(order)}

    g = nx.MultiDiGraph()
    g.add_nodes_from(name[n] for n in order)
    g.add_edges_from((name[r.src], name[r.dst]) for r in e.itertuples())
    pos = nx.circular_layout([name[n] for n in order])
    one_ccy = e["payment_currency"].nunique() == 1

    fig, ax = plt.subplots(figsize=(10, 9))
    nx.draw_networkx_edges(g, pos, edge_color=RED, width=2.5, arrowsize=24, arrowstyle="-|>",
                           node_size=1500, ax=ax)
    nx.draw_networkx_nodes(g, pos, node_color="#f5f5f5", edgecolors="#333", node_size=1500, ax=ax)
    nx.draw_networkx_labels(g, pos, font_size=14, font_weight="bold", ax=ax)
    # Payment details sit just outside the ring, level, so they never cover the arrows
    for r in e.itertuples():
        mid = (pos[name[r.src]] + pos[name[r.dst]]) / 2
        x, y = mid * 1.32
        ccy = "" if one_ccy else f" {r.payment_currency}"
        ax.text(x, y, f"{r.amount_paid:,.0f}{ccy}\n{r.timestamp:%d %b %H:%M}", ha="center", va="center",
                fontsize=9, color="#222")
    ax.set_xlim(-1.6, 1.6)
    ax.set_ylim(-1.5, 1.5)
    days = (e["timestamp"].max() - e["timestamp"].min()).total_seconds() / 86400
    ccy_note = f"amounts in {e['payment_currency'].iloc[0]}, " if one_ccy else ""
    ax.set_title(f"A laundering cycle the GNN flagged on every hop (HI-Small test weeks)\n"
                 f"{len(e)} payments through {len(order)} accounts in {days:.1f} days; money leaves A and "
                 f"returns to A\n{ccy_note}all via {'/'.join(e['payment_format'].unique())}; "
                 f"model probability {e['prob'].min():.3f}-{e['prob'].max():.3f} on every payment",
                 fontsize=11)
    ax.axis("off")
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=150, bbox_inches="tight")
    print(f"attempt {args.attempt:.0f}: {len(e)} payments, accounts {len(order)}, "
          f"min p {e['prob'].min():.3f} -> {args.out}")
    print(e[["timestamp", "src", "dst", "amount_paid", "payment_currency", "payment_format", "prob"]]
          .to_string(index=False))


if __name__ == "__main__":
    main()
