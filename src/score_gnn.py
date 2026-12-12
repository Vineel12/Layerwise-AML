"""Save a trained GNN's scores and embeddings for the validation and test periods (input to stack.py).

Run inside WSL (conda env `aml`):
    python src/score_gnn.py HI-Small --seeds 0 1 2

For every checkpoint it scores the val edges (in the train+val view) and the test edges (in the full view),
exactly as during training, and keeps two things per transaction:
    prob      the GNN's laundering probability
    emb_0..   the 25 numbers the head computes just before its final decision: the GNN's compressed
              "what this payment and its neighbourhood look like" summary
Train edges are skipped on purpose: the GNN has seen their labels, so its scores there are over-confident
and would teach a stacker to trust it too much.

Writes: results/preds/<name>_gnn_s<seed>.parquet  (edge_id, split, prob, emb_0..emb_24)
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd  # import before torch: import-order quirk in these versions
import torch

from gnn import CKPT, MultiGIN, add_ports, make_loader, run_batch
from graph import load, split_view

OUT = Path("results/preds")


@torch.no_grad()
def score(model, view, mask, args, dev) -> pd.DataFrame:
    loader, idx = make_loader(view, mask, args, shuffle=False)
    captured = {}
    hook = model.head[4].register_forward_hook(lambda m, i, o: captured.__setitem__("emb", o))
    pos, probs, embs = [], [], []
    for batch in loader:
        pos.append(idx[batch.input_id])  # positions of this batch's target edges in the view
        logits, _ = run_batch(model, batch, view, idx, dev, args.ego)
        probs.append(logits.softmax(-1)[:, 1].cpu())
        embs.append(captured["emb"].cpu())
    hook.remove()
    del loader
    pos = torch.cat(pos)
    emb = torch.cat(embs).numpy()
    df = pd.DataFrame(emb, columns=[f"emb_{i}" for i in range(emb.shape[1])])
    df.insert(0, "prob", torch.cat(probs).numpy())
    df.insert(0, "edge_id", view.edge_id[pos].numpy())
    return df


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("name")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--model", default="gin+rmp+ports+emlps+ego")
    ap.add_argument("--workers", type=int, default=4)
    cli = ap.parse_args()

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    g = load(cli.name)
    first = torch.load(CKPT / f"{cli.name}_{cli.model}_s{cli.seeds[0]}.pt", map_location="cpu", weights_only=False)
    if first["args"]["ports"]:
        add_ports(g)
    views = {s: split_view(g, s) for s in ["val", "test"]}
    OUT.mkdir(parents=True, exist_ok=True)

    for seed in cli.seeds:
        t0 = time.time()
        ck = torch.load(CKPT / f"{cli.name}_{cli.model}_s{seed}.pt", map_location="cpu", weights_only=False)
        args = argparse.Namespace(**ck["args"])
        args.workers, args.max_batches = cli.workers, None
        torch.manual_seed(0)  # neighbour sampling is random; fix it so reruns give the same scores
        model = MultiGIN(g.cat_sizes, g.edge_attr.shape[1], args.hidden, args.layers, args.dropout,
                         args.final_dropout, args.reverse_mp, args.emlps, args.ego).to(dev)
        model.load_state_dict(ck["state"])
        model.eval()
        parts = []
        for s, (view, mask) in views.items():
            df = score(model, view, mask, args, dev)
            df.insert(1, "split", s)
            parts.append(df)
        out = pd.concat(parts, ignore_index=True)
        path = OUT / f"{cli.name}_gnn_s{seed}.parquet"
        out.to_parquet(path, index=False)
        print(f"seed {seed}: {len(out):,} edges scored -> {path} | {(time.time() - t0) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
