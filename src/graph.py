"""Step 3: build the transaction graph as a PyTorch Geometric object and save it to disk.

Usage:
    python src/graph.py HI-Small
    python src/graph.py LI-Small

One Data object holds the full graph (all splits). Use `split_view(data, split)` to get the cumulative view:
    train view = train edges only            (score train edges)
    val view   = train + val edges           (score val edges)
    test view  = all edges                   (score test edges)

Saved: data/processed/<name>_graph.pt
    edge_index  [2, E] int64     sender -> receiver account ids (directed; parallel edges kept = multigraph)
    edge_attr   [E, 3] float32   log amount paid, log amount received, time (standardised on train)
    edge_cat    [E, 3] int64     payment currency, receiving currency, payment format (for embeddings)
    edge_time   [E]    int64     minutes since first transaction (for ports / ordering later)
    y           [E]    int64     1 = laundering
    split       [E]    int8      0 train, 1 val, 2 test
    edge_id     [E]    int64     row id in <name>.parquet
    x           [N, 1] float32   node features: constant 1 (the GNN learns everything from structure + edges)
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd  # import before torch / xgboost (import-order quirk in these versions)
import torch
from torch_geometric.data import Data

PROCESSED = Path("data/processed")
SPLITS = ["train", "val", "test"]
CONT_COLS = ["log_amount_paid", "log_amount_received", "t"]
CAT_COLS = ["payment_currency", "receiving_currency", "payment_format"]


def build(name: str) -> Data:
    cols = ["edge_id", "timestamp", "src", "dst", "amount_paid", "amount_received",
            "payment_currency", "receiving_currency", "payment_format", "is_laundering", "split"]
    df = pd.read_parquet(PROCESSED / f"{name}.parquet", columns=cols)
    n_nodes = len(pd.read_parquet(PROCESSED / f"{name}_accounts.parquet", columns=["node_id"]))

    t = ((df["timestamp"] - df["timestamp"].min()).dt.total_seconds() // 60).to_numpy(np.int64)
    split = df["split"].cat.codes.to_numpy(np.int8)
    cont = np.column_stack([
        np.log1p(df["amount_paid"].to_numpy()),
        np.log1p(df["amount_received"].to_numpy()),
        t.astype(np.float64),
    ]).astype(np.float32)
    # Standardise with train-period statistics only, so val/test never influence the scaling.
    mean, std = cont[split == 0].mean(0), cont[split == 0].std(0) + 1e-6
    cont = (cont - mean) / std

    data = Data(
        x=torch.ones(n_nodes, 1),
        edge_index=torch.from_numpy(np.stack([df["src"].to_numpy(), df["dst"].to_numpy()])).long(),
        edge_attr=torch.from_numpy(cont),
        edge_cat=torch.from_numpy(np.column_stack([df[c].cat.codes.to_numpy() for c in CAT_COLS])).long(),
        edge_time=torch.from_numpy(t),
        y=torch.from_numpy(df["is_laundering"].to_numpy()).long(),
        split=torch.from_numpy(split),
        edge_id=torch.from_numpy(df["edge_id"].to_numpy()),
        num_nodes=n_nodes,
    )
    data.attr_names = CONT_COLS
    data.cat_names = CAT_COLS
    data.cat_sizes = [len(df[c].cat.categories) for c in CAT_COLS]
    data.attr_mean, data.attr_std = mean.tolist(), std.tolist()
    return data


def split_view(data: Data, split: str) -> tuple[Data, torch.Tensor]:
    """Cumulative graph up to `split`, plus a boolean mask of the edges to score in that view."""
    rank = SPLITS.index(split)
    keep = data.split <= rank
    view = Data(
        x=data.x,
        edge_index=data.edge_index[:, keep],
        edge_attr=data.edge_attr[keep],
        edge_cat=data.edge_cat[keep],
        edge_time=data.edge_time[keep],
        y=data.y[keep],
        edge_id=data.edge_id[keep],
        num_nodes=data.num_nodes,
    )
    return view, data.split[keep] == rank


def load(name: str) -> Data:
    return torch.load(PROCESSED / f"{name}_graph.pt", weights_only=False)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("name", help="HI-Small or LI-Small")
    args = ap.parse_args()

    t0 = time.time()
    data = build(args.name)
    path = PROCESSED / f"{args.name}_graph.pt"
    torch.save(data, path)
    print(f"built in {time.time() - t0:.0f}s -> {path} ({path.stat().st_size / 1e6:.0f} MB)")

    # "Done when" checks
    rows = pd.read_parquet(PROCESSED / f"{args.name}.parquet", columns=["edge_id"]).shape[0]
    t0 = time.time()
    g = load(args.name)
    load_s = time.time() - t0
    print(f"nodes {g.num_nodes:,} | edges {g.num_edges:,} | parquet rows {rows:,} | "
          f"match: {g.num_edges == rows} | load {load_s:.1f}s")
    print(f"laundering edges: {int(g.y.sum()):,} | categories {dict(zip(g.cat_names, g.cat_sizes))}")
    for s in SPLITS:
        view, mask = split_view(g, s)
        print(f"{s:<5} view: {view.num_edges:>9,} edges, scoring {int(mask.sum()):>9,} "
              f"({int(view.y[mask].sum()):,} laundering)")
    assert g.num_edges == rows, "edge count does not match transaction count"


if __name__ == "__main__":
    main()
