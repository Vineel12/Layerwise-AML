"""Step 6: explain the GNN's flags and check them against IBM's ground-truth laundering patterns.

Run inside WSL (conda env `aml`):
    python src/explain.py HI-Small                                   # best model, seed 1, 300 explanations (IG)
    python src/explain.py HI-Small --method gnnexplainer             # classic learned-mask explainer
    python src/explain.py HI-Small --model gin+rmp --seed 0 --n-explain 50

What it does:
    1. Scores every test-period transaction with a trained checkpoint and flags those above the
       threshold that was tuned on validation.
    2. Reads <name>_Patterns.txt (the 370 laundering attempts IBM injected, each with its shape) and
       reports how many flags sit inside a known attempt, recall per pattern shape, and whether whole
       attempts are caught or only fragments.
    3. Explains a sample of flags by giving every neighbouring transaction an importance score:
         ig            Integrated Gradients (default): fade all neighbours in from 0 to 1 and add up how
                       much each pushes the score towards "laundering". On 100 HI-Small flags it found
                       46% of the reachable same-attempt transactions vs 28% for GNNExplainer.
         gnnexplainer  learns a 0-1 mask that keeps the prediction while switching off as much as possible.
       The top-k transactions are the explanation. We check that they belong to the same laundering
       attempt and guess their shape (fan-in, cycle, ...) to compare with the ground truth.

Outputs (results/explain/):
    <name>_scores.parquet        test transactions: edge_id, prob, flagged, y, pattern, attempt
    <name>_explanations_<method>.parquet  per explained flag: its top-k transactions with importance and rank,
                                 plus the guessed shape
    <name>_summary_<method>.md   the tables printed at the end
"""
from __future__ import annotations

import argparse
import os
import re
import time

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd  # import before torch (import-order quirk)
import torch
from torch_geometric.loader import LinkNeighborLoader

from gnn import CKPT, MultiGIN, add_ports, make_loader, predict, with_reverse_edges
from graph import PROCESSED, load, split_view

RAW = Path("data/raw")
OUT = Path("results/explain")
SHAPES = ["FAN-IN", "FAN-OUT", "CYCLE", "SCATTER-GATHER", "GATHER-SCATTER"]  # recognisable from edges
# A 2-hop view around one transaction often shows only half of a two-stage pattern: a transaction in the
# "scatter" half of gather-scatter sees a fan-out. These guesses count as consistent with the true shape.
PARTS = {"GATHER-SCATTER": {"FAN-IN", "FAN-OUT"}, "SCATTER-GATHER": {"FAN-OUT", "FAN-IN"}}


# ---------------- ground truth ----------------

def read_patterns(name: str) -> pd.DataFrame:
    """One row per transaction listed in <name>_Patterns.txt, with its attempt number and shape."""
    rows, attempt, shape = [], -1, None
    for line in (RAW / f"{name}_Patterns.txt").read_text().splitlines():
        if line.startswith("BEGIN LAUNDERING ATTEMPT"):
            attempt += 1
            shape = re.match(r"BEGIN LAUNDERING ATTEMPT - ([A-Z-]+)", line).group(1)
        elif line.startswith("END") or not line.strip():
            continue
        else:
            f = line.split(",")
            rows.append((f[0], int(f[1]), f[2], int(f[3]), f[4], round(float(f[5]), 2), attempt, shape))
    return pd.DataFrame(rows, columns=["ts", "from_bank", "from_account", "to_bank", "to_account",
                                       "amount_paid", "attempt", "pattern"])


def label_patterns(name: str) -> pd.DataFrame:
    """edge_id -> (attempt, pattern) by matching time, both accounts and amount against the parquet."""
    cols = ["edge_id", "timestamp", "from_bank", "from_account", "to_bank", "to_account", "amount_paid"]
    df = pd.read_parquet(PROCESSED / f"{name}.parquet", columns=cols)
    df["ts"] = df["timestamp"].dt.strftime("%Y/%m/%d %H:%M")
    df["from_bank"] = df["from_bank"].astype(int)  # the parquet dropped leading zeros ("021174" -> "21174")
    df["to_bank"] = df["to_bank"].astype(int)
    df["amount_paid"] = df["amount_paid"].round(2)
    pat = read_patterns(name).drop_duplicates(["ts", "from_bank", "from_account", "to_bank", "to_account",
                                               "amount_paid"])
    key = ["ts", "from_bank", "from_account", "to_bank", "to_account", "amount_paid"]
    m = df[["edge_id"] + key].merge(pat, on=key, how="inner")
    print(f"patterns: {len(pat):,} listed transactions, {len(m):,} matched to the data")
    return m[["edge_id", "attempt", "pattern"]].drop_duplicates("edge_id")


# ---------------- GNNExplainer ----------------

def attach_mask_hooks(model: MultiGIN) -> list:
    """Every conv multiplies each message by `conv.xmask` when it is set (None = no masking)."""
    convs = list(model.convs) + (list(model.rev_convs) if model.rev_convs is not None else [])
    for c in convs:
        c.xmask = None
        c.register_message_forward_hook(
            lambda mod, inp, out: out if mod.xmask is None else out * mod.xmask.view(-1, 1))
    return convs


def explain_one(model, batch, tgt_attr, tgt_cat, n_view_edges, dev, args):
    """GNNExplainer on one flagged transaction. Returns (original edge positions, importance, prob)."""
    batch = batch.to(dev)
    x = torch.cat([batch.x, torch.zeros(batch.x.shape[0], 1, device=dev)], 1) if args.ego else batch.x
    if args.ego:
        x[batch.edge_label_index.reshape(-1), 1] = 1.0
    edge_dir = batch.edge_dir if "edge_dir" in batch else torch.zeros(batch.num_edges, dtype=torch.long, device=dev)
    fwd = edge_dir == 0
    # The forward copy and the reversed copy of a transaction share one importance value.
    orig = batch.e_id % n_view_edges
    uniq, inv = orig.unique(return_inverse=True)
    logit = torch.nn.Parameter(0.1 * torch.randn(len(uniq), device=dev))
    opt = torch.optim.Adam([logit], lr=args.lr)

    def forward(mask):
        for i in range(len(model.convs)):
            if model.reverse_mp:
                model.convs[i].xmask, model.rev_convs[i].xmask = mask[inv[fwd]], mask[inv[~fwd]]
            else:
                model.convs[i].xmask = mask[inv]
        out = model(x, batch.edge_index, edge_dir, batch.edge_attr, batch.edge_cat,
                    batch.edge_label_index[0], batch.edge_label_index[1], tgt_attr, tgt_cat)
        return out[0]  # raw scores [not laundering, laundering]

    with torch.no_grad():
        prob = forward(torch.ones(len(uniq), device=dev)).softmax(-1)[1].item()
    if args.method == "ig":
        # Integrated Gradients: fade every transaction in together from 0 to 1 and add up how much
        # each one pushes the laundering margin along the way. Deterministic; can be negative.
        total = torch.zeros(len(uniq), device=dev)
        for a in (torch.arange(args.ig_steps, device=dev) + 0.5) / args.ig_steps:
            m = torch.full((len(uniq),), float(a), device=dev, requires_grad=True)
            z = forward(m)
            (grad,) = torch.autograd.grad(z[1] - z[0], m)
            total += grad
        importance = (total / args.ig_steps).detach()
        clear_masks(model)
        return uniq.cpu().numpy(), importance.cpu().numpy(), prob
    for _ in range(args.steps):
        m = logit.sigmoid()
        ent = -(m * (m + 1e-12).log() + (1 - m) * (1 - m + 1e-12).log()).mean()
        # keep the laundering prediction, use as few transactions as possible, make each mask near 0 or 1
        z = forward(m)
        # "margin" = laundering score minus normal score. Unlike log-probability it doesn't flatten out
        # when the model is 99.9% sure, so the explainer still feels which transactions matter.
        fit = z[1] - z[0] if args.objective == "margin" else z.log_softmax(-1)[1]
        loss = -fit + args.size_coef * m.sum() + args.ent_coef * ent
        opt.zero_grad()
        loss.backward()
        opt.step()
    clear_masks(model)
    return uniq.cpu().numpy(), logit.sigmoid().detach().cpu().numpy(), prob


def clear_masks(model) -> None:
    for c in list(model.convs) + (list(model.rev_convs) if model.rev_convs is not None else []):
        c.xmask = None


def guess_shape(src: np.ndarray, dst: np.ndarray, t_src: int, t_dst: int) -> str:
    """Name the shape formed by the explanation's transactions, using the 5 shapes visible in edges."""
    G = nx.DiGraph()
    G.add_edges_from((int(s), int(d)) for s, d in zip(src, dst) if s != d)
    if G.number_of_edges() == 0:
        return "other"
    for cyc in nx.simple_cycles(G, length_bound=12):
        if t_src in cyc or t_dst in cyc:
            return "CYCLE"
    out_hubs = [n for n in G if G.out_degree(n) >= 3]
    in_hubs = [n for n in G if G.in_degree(n) >= 3]
    for a in out_hubs:  # scatter from a, gather into b through 2+ middle accounts
        for b in in_hubs:
            if len(set(G.successors(a)) & set(G.predecessors(b))) >= 2:
                return "SCATTER-GATHER"
    if any(G.in_degree(n) >= 3 and G.out_degree(n) >= 3 for n in G):
        return "GATHER-SCATTER"
    if out_hubs and in_hubs:
        best_out = max(G.out_degree(n) for n in out_hubs)
        best_in = max(G.in_degree(n) for n in in_hubs)
        return "FAN-OUT" if best_out >= best_in else "FAN-IN"
    if out_hubs:
        return "FAN-OUT"
    if in_hubs:
        return "FAN-IN"
    return "other"


# ---------------- report ----------------

def pct(a, b) -> str:
    return f"{100 * a / b:.1f}%" if b else "n/a"


def coverage_report(sc: pd.DataFrame) -> list[str]:
    fl = sc[sc.flagged]
    lines = [
        "## Flags vs ground truth (test period)",
        "",
        f"- Test transactions: {len(sc):,}; laundering: {int(sc.y.sum()):,}; flagged: {len(fl):,}",
        f"- Flags that are laundering (precision): {pct(fl.y.sum(), len(fl))}",
        f"- Flags inside a known laundering attempt from Patterns.txt: {pct(fl.pattern.notna().sum(), len(fl))}",
        f"- Laundering transactions caught (recall): {pct(fl.y.sum(), sc.y.sum())}"
        f" | in Patterns.txt: {pct((fl.pattern.notna()).sum(), sc.pattern.notna().sum())}"
        f" | not in Patterns.txt: {pct(((fl.y == 1) & fl.pattern.isna()).sum(), ((sc.y == 1) & sc.pattern.isna()).sum())}",
        "",
        "| Pattern | Test transactions | Recall | Attempts | Whole attempt caught | Partly | Missed |",
        "|---|---|---|---|---|---|---|",
    ]
    pat = sc[sc.pattern.notna()]
    att = pat.groupby(["pattern", "attempt"]).flagged.mean().reset_index()
    for p, grp in pat.groupby("pattern"):
        a = att[att.pattern == p].flagged
        lines.append(f"| {p} | {len(grp):,} | {pct(grp.flagged.sum(), len(grp))} | {len(a)} | "
                     f"{pct((a == 1).sum(), len(a))} | {pct(((a > 0) & (a < 1)).sum(), len(a))} | "
                     f"{pct((a == 0).sum(), len(a))} |")
    a = att.flagged
    lines.append(f"| **All** | {len(pat):,} | {pct(pat.flagged.sum(), len(pat))} | {len(a)} | "
                 f"{pct((a == 1).sum(), len(a))} | {pct(((a > 0) & (a < 1)).sum(), len(a))} | "
                 f"{pct((a == 0).sum(), len(a))} |")
    return lines


def explanation_report(ex: pd.DataFrame, k: int, method: str) -> list[str]:
    per = ex.drop_duplicates("target")
    inp = per[per.target_attempt.notna()].copy()
    inp["avail"] = (inp.base_share * inp.subgraph_edges).round()  # attempt transactions the model could see
    inp["ceiling"] = np.minimum(inp.avail, k) / k
    lines = [
        "",
        f"## {method} on {len(per)} flagged transactions (top {k} neighbours each)",
        "",
        f"- Flags explained that are inside a known attempt: {len(inp)}",
        f"- Of their top-{k} transactions, share in the SAME attempt: {100 * inp.same_share.mean():.1f}% "
        f"(chance level, i.e. share of the sampled neighbourhood in that attempt: {100 * inp.base_share.mean():.1f}%)",
        f"- Same-attempt transactions inside the 2-hop view (median): {inp.avail.median():.0f}; "
        f"best possible top-{k} share: {100 * inp.ceiling.mean():.1f}%; "
        f"found {100 * (inp.same_share * k).sum() / max(np.minimum(inp.avail, k).sum(), 1):.1f}% of what was reachable",
        f"- Median model probability on the explained flags: {per.prob.median():.3f}",
        "",
        "Shape guessed from the explanation vs the true pattern (rows = truth):",
        "",
        "| True \\ guessed | " + " | ".join(SHAPES + ["other"]) + " | exact | consistent |",
        "|---|" + "---|" * (len(SHAPES) + 3),
    ]
    for p, grp in inp.groupby("target_pattern"):
        counts = grp.shape_guess.value_counts()
        cells = [str(counts.get(s, 0)) for s in SHAPES + ["other"]]
        exact = pct((grp.shape_guess == p).sum(), len(grp)) if p in SHAPES else "-"
        ok = grp.shape_guess.apply(lambda g: g == p or g in PARTS.get(p, set()))
        cons = pct(ok.sum(), len(grp)) if p in SHAPES else "-"
        lines.append(f"| {p} | " + " | ".join(cells) + f" | {exact} | {cons} |")
    shaped = inp[inp.target_pattern.isin(SHAPES)]
    lines.append("")
    ok = [g == t or g in PARTS.get(t, set()) for g, t in zip(shaped.shape_guess, shaped.target_pattern)]
    lines.append(f"Shape on the 5 edge-visible shapes ({len(shaped)} flags): exact {pct((shaped.shape_guess == shaped.target_pattern).sum(), len(shaped))}, "
                 f"consistent (incl. the visible half of a two-stage pattern) {pct(sum(ok), len(shaped))}. "
                 "BIPARTITE, STACK and RANDOM have no simple edge signature.")
    return lines


# ---------------- main ----------------

def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("name", help="HI-Small or LI-Small")
    ap.add_argument("--model", default="gin+rmp+ports+emlps+ego")
    ap.add_argument("--seed", type=int, default=1, help="which checkpoint (seed 1 had the best val F1)")
    ap.add_argument("--n-explain", type=int, default=300, help="flags to run GNNExplainer on")
    ap.add_argument("--top-k", type=int, default=10, help="transactions kept per explanation")
    ap.add_argument("--steps", type=int, default=150, help="GNNExplainer optimisation steps")
    ap.add_argument("--lr", type=float, default=0.03)
    ap.add_argument("--size-coef", type=float, default=0.005, help="penalty per unit of mask kept (sparsity)")
    ap.add_argument("--ent-coef", type=float, default=1.0, help="push each mask towards 0 or 1")
    ap.add_argument("--objective", choices=["logprob", "margin"], default="logprob",
                    help="GNNExplainer only: preserve log-probability (classic) or the raw score margin")
    ap.add_argument("--method", choices=["ig", "gnnexplainer"], default="ig",
                    help="gnnexplainer = learned soft mask; ig = Integrated Gradients on the mask")
    ap.add_argument("--ig-steps", type=int, default=32)
    ap.add_argument("--workers", type=int, default=4)
    cli = ap.parse_args()
    t0 = time.time()

    ck = torch.load(CKPT / f"{cli.name}_{cli.model}_s{cli.seed}.pt", map_location="cpu", weights_only=False)
    args = argparse.Namespace(**ck["args"])
    args.workers, args.max_batches = cli.workers, None
    args.lr, args.steps, args.size_coef, args.ent_coef, args.objective, args.method, args.ig_steps = (
        cli.lr, cli.steps, cli.size_coef, cli.ent_coef, cli.objective, cli.method, cli.ig_steps)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(0)

    g = load(cli.name)
    if args.ports:
        add_ports(g)
    model = MultiGIN(g.cat_sizes, g.edge_attr.shape[1], args.hidden, args.layers, args.dropout,
                     args.final_dropout, args.reverse_mp, args.emlps, args.ego).to(dev)
    model.load_state_dict(ck["state"])
    model.eval()
    print(f"{cli.name} | {cli.model} seed {cli.seed} | threshold {ck['thr']:.4f} | {dev}")

    # 1. score the test period
    view, mask = split_view(g, "test")
    loader, idx = make_loader(view, mask, args, shuffle=False)
    y, p = predict(model, loader, view, idx, dev, args)
    del loader
    sc = pd.DataFrame({"edge_id": g.edge_id[idx].numpy(), "pos": idx.numpy(), "prob": p, "y": y})
    sc["flagged"] = sc.prob >= ck["thr"]
    print(f"scored {len(sc):,} test transactions ({time.time() - t0:.0f}s)")

    # 2. ground truth
    sc = sc.merge(label_patterns(cli.name), on="edge_id", how="left")
    report = [f"# Explanations: {cli.name}, {cli.model}, seed {cli.seed}", ""] + coverage_report(sc)
    OUT.mkdir(parents=True, exist_ok=True)
    sc.drop(columns="pos").to_parquet(OUT / f"{cli.name}_scores.parquet", index=False)

    # 3. GNNExplainer on a random sample of flags, one sampled 2-hop neighbourhood each
    flags = sc[sc.flagged].sample(n=min(cli.n_explain, int(sc.flagged.sum())), random_state=0)
    pos = torch.from_numpy(flags.pos.to_numpy())
    sample_view = with_reverse_edges(view) if args.reverse_mp else view
    one = LinkNeighborLoader(sample_view, num_neighbors=[args.neighbors] * args.layers,
                             edge_label_index=view.edge_index[:, pos], batch_size=1, shuffle=False)
    convs = attach_mask_hooks(model)
    for prm in model.parameters():
        prm.requires_grad_(False)
    attempt_of = dict(zip(sc.pos, sc.attempt))
    eid = g.edge_id.numpy()
    src_all, dst_all = view.edge_index.numpy()
    rows = []
    for j, batch in enumerate(one):
        tp = int(pos[j])
        edges, imp, prob = explain_one(model, batch, view.edge_attr[tp:tp + 1].to(dev),
                                       view.edge_cat[tp:tp + 1].to(dev), view.num_edges, dev, args)
        keep = edges != tp  # the flagged transaction itself is not part of its own explanation
        edges, imp = edges[keep], imp[keep]
        order = np.argsort(-imp)[:cli.top_k]
        top, top_imp = edges[order], imp[order]
        t_att = attempt_of.get(tp)
        in_att = np.array([attempt_of.get(int(e)) == t_att for e in top]) if pd.notna(t_att) else np.zeros(len(top), bool)
        base = np.mean([attempt_of.get(int(e)) == t_att for e in edges]) if pd.notna(t_att) else np.nan
        shape = guess_shape(src_all[top], dst_all[top], int(src_all[tp]), int(dst_all[tp]))
        for r, (e, w, s) in enumerate(zip(top, top_imp, in_att)):
            rows.append({"target": int(eid[tp]), "edge_id": int(eid[e]), "rank": r + 1, "importance": float(w),
                         "same_attempt": bool(s), "prob": prob, "target_y": int(flags.y.iloc[j]),
                         "target_attempt": t_att, "target_pattern": flags.pattern.iloc[j],
                         "same_share": float(in_att.mean()) if pd.notna(t_att) else np.nan,
                         "base_share": base, "shape_guess": shape, "subgraph_edges": len(edges)})
        if (j + 1) % 50 == 0:
            print(f"  explained {j + 1}/{len(flags)} ({time.time() - t0:.0f}s)", flush=True)
    del convs
    ex = pd.DataFrame(rows)
    ex.to_parquet(OUT / f"{cli.name}_explanations_{cli.method}.parquet", index=False)

    report += explanation_report(ex, cli.top_k, "Integrated Gradients" if cli.method == "ig" else f"GNNExplainer ({cli.objective})")
    text = "\n".join(report) + "\n"
    (OUT / f"{cli.name}_summary_{cli.method}.md").write_text(text)
    print(text)
    print(f"done in {(time.time() - t0) / 60:.1f} min -> {OUT}/")


if __name__ == "__main__":
    main()
