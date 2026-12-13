"""Steps 4-5: GIN edge classifier on neighbour-sampled mini-batches, plus IBM Multi-GNN's adaptations as flags.

Run inside WSL (conda env `aml`):
    python src/gnn.py HI-Small --seeds 0 1 2                                         # plain GIN
    python src/gnn.py HI-Small --seeds 0 1 2 --reverse-mp --ports --emlps --ego      # full Multi-GIN
    ... --lr-plateau --epochs 30 --patience 6                                        # + learning-rate decay
    ... --select-on prauc                                                            # pick epoch by val PR-AUC

How one training step works:
    1. LinkNeighborLoader picks 8,192 target transactions and samples up to 100 + 100 neighbouring
       transactions around their two accounts (2 hops) from the cumulative graph view.
    2. GIN layers pass messages along those sampled edges, so each account's vector summarises
       the money flowing into it.
    3. The head reads [sender vector, receiver vector, the transaction's vector] -> laundering or not.

Adaptations (Egressy et al., AAAI 2024):
    --reverse-mp  also pass messages backwards along each transaction (separate weights), so an account
                  learns where its money WENT, not only where it came from. Needed for fan-out, scatter-gather.
    --ports       number each account's counterparties in order of first contact and give every
                  transaction its in-port / out-port as features, so the model can tell edges apart.
    --emlps       update transaction (edge) vectors after every layer from both endpoints' vectors.
    --ego         mark the two accounts of each target transaction, so the model knows whose
                  neighbourhood it is looking at (helps detect cycles that return to the sender).
"""
from __future__ import annotations

import argparse
import copy
import os
import time

# Batches vary in size, which fragments GPU memory; expandable segments let PyTorch reuse it.
# Without this, reserved memory can exceed the 8 GB card and spill into (much slower) system RAM.
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd  # import before torch: import-order quirk in these versions
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import average_precision_score
from torch_geometric.data import Data
from torch_geometric.loader import LinkNeighborLoader
from torch_geometric.nn import GINEConv

from graph import load, split_view
from metrics import METRICS, best_threshold, log_row, test_scores

CKPT = Path("checkpoints")


# ---------------- adaptations applied to the data ----------------

def port_numbers(node: np.ndarray, other: np.ndarray, t: np.ndarray) -> np.ndarray:
    """For each edge: the rank of `other` among `node`'s counterparties, ordered by first contact time.
    Parallel edges to the same counterparty share a port. Depends only on earlier edges, so computing
    it once on the full graph gives the same numbers every cumulative view would (no leakage)."""
    df = pd.DataFrame({"node": node, "other": other, "t": t})
    first = df.groupby(["node", "other"], sort=False)["t"].min().reset_index()
    first = first.sort_values(["node", "t", "other"], kind="stable")
    first["port"] = first.groupby("node").cumcount()
    return df.merge(first[["node", "other", "port"]], on=["node", "other"], how="left")["port"].to_numpy()


def add_ports(g: Data) -> None:
    src, dst = g.edge_index.numpy()
    t = g.edge_time.numpy()
    ports = np.column_stack([port_numbers(dst, src, t), port_numbers(src, dst, t)]).astype(np.float32)
    ports = np.log1p(ports)  # hubs have thousands of counterparties; log keeps the scale sane
    train = (g.split == 0).numpy()
    ports = (ports - ports[train].mean(0)) / (ports[train].std(0) + 1e-6)
    g.edge_attr = torch.cat([g.edge_attr, torch.from_numpy(ports)], dim=1)
    g.attr_names = list(g.attr_names) + ["in_port", "out_port"]


def with_reverse_edges(view: Data) -> Data:
    """Append a reversed copy of every edge (edge_dir=1). The sampler only follows edges INTO a node,
    so the reversed copies are what let it reach the accounts that received money from it."""
    E = view.num_edges
    return Data(
        x=view.x,
        edge_index=torch.cat([view.edge_index, view.edge_index.flip(0)], dim=1),
        edge_attr=torch.cat([view.edge_attr, view.edge_attr]),
        edge_cat=torch.cat([view.edge_cat, view.edge_cat]),
        edge_dir=torch.cat([torch.zeros(E, dtype=torch.long), torch.ones(E, dtype=torch.long)]),
        y=torch.cat([view.y, view.y]),
        num_nodes=view.num_nodes,
    )


# ---------------- model ----------------

class EdgeEncoder(nn.Module):
    """Turn a transaction's raw fields into a vector: numbers as-is, categories via learned embeddings."""

    def __init__(self, cat_sizes: list[int], n_cont: int, hidden: int, emb_dim: int = 8):
        super().__init__()
        self.embs = nn.ModuleList(nn.Embedding(s, emb_dim) for s in cat_sizes)
        self.lin = nn.Linear(n_cont + emb_dim * len(cat_sizes), hidden)

    def forward(self, cont: torch.Tensor, cat: torch.Tensor) -> torch.Tensor:
        parts = [cont] + [emb(cat[:, i]) for i, emb in enumerate(self.embs)]
        return self.lin(torch.cat(parts, dim=-1))


def gine(hidden: int) -> GINEConv:
    return GINEConv(nn.Sequential(nn.Linear(hidden, hidden), nn.ReLU(), nn.Linear(hidden, hidden)), edge_dim=hidden)


class MultiGIN(nn.Module):
    def __init__(self, cat_sizes, n_cont, hidden=66, layers=2, dropout=0.01, final_dropout=0.1,
                 reverse_mp=False, emlps=False, ego=False):
        super().__init__()
        self.reverse_mp, self.use_emlps = reverse_mp, emlps
        self.node_enc = nn.Linear(2 if ego else 1, hidden)
        self.edge_enc = EdgeEncoder(cat_sizes, n_cont, hidden)
        self.convs = nn.ModuleList(gine(hidden) for _ in range(layers))
        self.rev_convs = nn.ModuleList(gine(hidden) for _ in range(layers)) if reverse_mp else None
        self.emlps = nn.ModuleList(
            nn.Sequential(nn.Linear(3 * hidden, hidden), nn.ReLU(), nn.Linear(hidden, hidden))
            for _ in range(layers)) if emlps else None
        self.norms = nn.ModuleList(nn.BatchNorm1d(hidden) for _ in range(layers))
        self.dropout = dropout
        self.head = nn.Sequential(
            nn.Linear(3 * hidden, 50), nn.ReLU(), nn.Dropout(final_dropout),
            nn.Linear(50, 25), nn.ReLU(), nn.Dropout(final_dropout),
            nn.Linear(25, 2),
        )

    def forward(self, x, edge_index, edge_dir, e_cont, e_cat, tgt_src, tgt_dst, tgt_cont, tgt_cat):
        h = self.node_enc(x)
        e = self.edge_enc(e_cont, e_cat)
        t = self.edge_enc(tgt_cont, tgt_cat)  # the target transactions' own vectors
        fwd = edge_dir == 0 if self.reverse_mp else None
        for i, norm in enumerate(self.norms):
            if self.reverse_mp:
                # forward and backward messages use separate weights, then are averaged
                m = (self.convs[i](h, edge_index[:, fwd], e[fwd])
                     + self.rev_convs[i](h, edge_index[:, ~fwd], e[~fwd])) / 2
            else:
                m = self.convs[i](h, edge_index, e)
            h = (h + F.relu(norm(m))) / 2  # residual average (as in IBM's Multi-GNN)
            h = F.dropout(h, self.dropout, self.training)
            if self.use_emlps:
                e = e + self.emlps[i](torch.cat([h[edge_index[0]], h[edge_index[1]], e], dim=-1)) / 2
                t = t + self.emlps[i](torch.cat([h[tgt_src], h[tgt_dst], t], dim=-1)) / 2
        return self.head(torch.cat([h[tgt_src], h[tgt_dst], t], dim=-1))


# ---------------- data loading ----------------

def make_loader(view, mask, args, shuffle):
    """Mini-batches of target edges (those in `mask`) with their sampled 2-hop neighbourhoods."""
    idx = mask.nonzero().view(-1)
    sample_view = with_reverse_edges(view) if args.reverse_mp else view
    loader = LinkNeighborLoader(
        sample_view,
        num_neighbors=[args.neighbors] * args.layers,
        edge_label_index=view.edge_index[:, idx],
        edge_label=view.y[idx],
        batch_size=args.batch_size,
        shuffle=shuffle,
        num_workers=args.workers,
        persistent_workers=args.workers > 0,
    )
    return loader, idx


def run_batch(model, batch, view, idx, dev, ego: bool):
    tgt = idx[batch.input_id]  # positions of this batch's target edges in the view
    batch = batch.to(dev)
    x = batch.x
    if ego:
        mark = torch.zeros(x.shape[0], 1, device=dev)
        mark[batch.edge_label_index.reshape(-1)] = 1.0
        x = torch.cat([x, mark], dim=1)
    edge_dir = batch.edge_dir if "edge_dir" in batch else torch.zeros(batch.num_edges, dtype=torch.long, device=dev)
    logits = model(x, batch.edge_index, edge_dir, batch.edge_attr, batch.edge_cat,
                   batch.edge_label_index[0], batch.edge_label_index[1],
                   view.edge_attr[tgt].to(dev), view.edge_cat[tgt].to(dev))
    return logits, batch.edge_label


@torch.no_grad()
def predict(model, loader, view, idx, dev, args):
    model.eval()
    probs, ys = [], []
    for i, batch in enumerate(loader):
        if args.max_batches and i >= args.max_batches:
            break
        logits, y = run_batch(model, batch, view, idx, dev, args.ego)
        probs.append(logits.softmax(-1)[:, 1].cpu())
        ys.append(y.cpu())
    return torch.cat(ys).numpy(), torch.cat(probs).numpy()


# ---------------- training ----------------

def train_one_seed(g, args, seed, dev):
    torch.manual_seed(seed)
    np.random.seed(seed)
    views = {s: split_view(g, s) for s in ["train", "val", "test"]}
    loaders = {s: make_loader(v, m, args, shuffle=(s == "train")) for s, (v, m) in views.items()}

    model = MultiGIN(g.cat_sizes, g.edge_attr.shape[1], args.hidden, args.layers, args.dropout,
                     args.final_dropout, args.reverse_mp, args.emlps, args.ego).to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    # --lr-plateau: halve the step size whenever val F1 hasn't improved for 2 epochs, so late training
    # settles into a good solution instead of overshooting it (val F1 swung by 30 points at a fixed rate)
    sched = (torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="max", factor=0.5, patience=2)
             if args.lr_plateau else None)
    class_w = torch.tensor([1.0, args.pos_weight], device=dev)

    best = {"val_f1": -1.0, "score": -1.0}
    bad_epochs = 0
    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        model.train()
        loader, idx = loaders["train"]
        total, n = 0.0, 0
        for i, batch in enumerate(loader):
            if args.max_batches and i >= args.max_batches:
                break
            logits, y = run_batch(model, batch, views["train"][0], idx, dev, args.ego)
            loss = F.cross_entropy(logits, y, weight=class_w)
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += loss.item() * len(y)
            n += len(y)

        loader, idx = loaders["val"]
        y_val, p_val = predict(model, loader, views["val"][0], idx, dev, args)
        thr, val_f1 = best_threshold(y_val, p_val)
        val_ap = average_precision_score(y_val, p_val)
        # what decides "best epoch" (and early stopping): threshold-tuned F1 by default, or --select-on prauc,
        # which scores the whole ranking and so jumps around less from epoch to epoch
        score = val_ap if args.select_on == "prauc" else val_f1
        if sched:
            sched.step(score)
        mem = torch.cuda.max_memory_allocated() / 1e9 if dev.type == "cuda" else 0
        res = torch.cuda.max_memory_reserved() / 1e9 if dev.type == "cuda" else 0
        print(f"  epoch {epoch:>2} | loss {total / max(n, 1):.4f} | val F1 {val_f1 * 100:5.2f} | val PR-AUC {val_ap * 100:5.2f} "
              f"| lr {opt.param_groups[0]['lr']:.4g} | {time.time() - t0:.0f}s | peak VRAM {mem:.2f} GB used / {res:.2f} GB reserved", flush=True)

        if score > best["score"]:
            best = {"val_f1": val_f1, "score": score, "thr": thr, "epoch": epoch,
                    "state": copy.deepcopy(model.state_dict())}
            bad_epochs = 0
        else:
            bad_epochs += 1
            if bad_epochs >= args.patience:
                print(f"  early stop: no val improvement for {args.patience} epochs")
                break

    model.load_state_dict(best["state"])
    CKPT.mkdir(exist_ok=True)
    torch.save({"state": best["state"], "args": vars(args), "thr": best["thr"]},
               CKPT / f"{args.name}_{args.model_name}_s{seed}.pt")
    loader, idx = loaders["test"]
    y_test, p_test = predict(model, loader, views["test"][0], idx, dev, args)
    return best, test_scores(y_test, p_test, best["thr"])


def already_done(dataset: str, model: str, seed: int) -> bool:
    if not METRICS.exists():
        return False
    df = pd.read_csv(METRICS)
    return bool(((df["dataset"] == dataset) & (df["model"] == model) & (df["seed"] == seed)).any())


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("name", help="HI-Small or LI-Small")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0])
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--patience", type=int, default=5, help="stop after this many epochs without val gain")
    ap.add_argument("--reverse-mp", action="store_true")
    ap.add_argument("--ports", action="store_true")
    ap.add_argument("--emlps", action="store_true")
    ap.add_argument("--ego", action="store_true")
    # Defaults follow IBM Multi-GNN's tuned GIN settings for HI-Small
    ap.add_argument("--hidden", type=int, default=66)
    ap.add_argument("--layers", type=int, default=2)
    ap.add_argument("--neighbors", type=int, default=100, help="sampled neighbours per hop")
    ap.add_argument("--batch-size", type=int, default=8192)
    ap.add_argument("--lr", type=float, default=0.006)
    ap.add_argument("--select-on", choices=["f1", "prauc"], default="f1",
                    help="val metric that picks the best epoch (saved as model '...+prauc' when prauc)")
    ap.add_argument("--lr-plateau", action="store_true",
                    help="halve the learning rate after 2 epochs without val gain (saved as model '...+plateau')")
    ap.add_argument("--pos-weight", type=float, default=6.27, help="loss weight on laundering edges")
    ap.add_argument("--dropout", type=float, default=0.01)
    ap.add_argument("--final-dropout", type=float, default=0.1)
    ap.add_argument("--workers", type=int, default=4, help="CPU processes preparing batches")
    ap.add_argument("--max-batches", type=int, default=None, help="debug: cap batches per pass")
    ap.add_argument("--no-log", action="store_true", help="debug: don't write results/metrics.csv")
    ap.add_argument("--resume", action="store_true", help="skip seeds already logged for this model")
    args = ap.parse_args()
    adaptations = [n for n, on in (("rmp", args.reverse_mp), ("ports", args.ports),
                                   ("emlps", args.emlps), ("ego", args.ego)) if on]
    args.model_name = "+".join(["gin"] + adaptations + (["plateau"] if args.lr_plateau else [])
                               + (["prauc"] if args.select_on == "prauc" else []))

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    g = load(args.name)
    if args.ports:
        t0 = time.time()
        add_ports(g)
        print(f"ports added ({time.time() - t0:.0f}s)")
    print(f"{args.name} | {args.model_name} | {g.num_nodes:,} accounts, {g.num_edges:,} transactions | {dev}")
    for seed in args.seeds:
        if args.resume and already_done(args.name, args.model_name, seed):
            print(f"seed {seed}: already in {METRICS}, skipping")
            continue
        print(f"seed {seed}")
        t0 = time.time()
        best, scores = train_one_seed(g, args, seed, dev)
        row = {
            "time": datetime.now().isoformat(timespec="seconds"), "dataset": args.name, "model": args.model_name,
            "flags": f"h={args.hidden},L={args.layers},nb={args.neighbors},bs={args.batch_size},"
                     f"lr={args.lr},pos_w={args.pos_weight}",
            "seed": seed, "best_iter": best["epoch"], "threshold": round(best["thr"], 4),
            "val_f1": round(best["val_f1"] * 100, 2), **scores,
        }
        if not args.no_log:
            log_row(row)
        print(f"seed {seed}: val F1 {row['val_f1']} | test F1 {row['test_f1']} "
              f"(P {row['test_precision']} / R {row['test_recall']}) | PR-AUC {row['test_pr_auc']} "
              f"| best epoch {best['epoch']} | {(time.time() - t0) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
