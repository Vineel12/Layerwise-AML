"""Step 2a: hand-made graph features for every transaction (edge), for the tree baseline.

Usage:
    python src/features.py HI-Small
    python src/features.py LI-Small

No-leakage rule (cumulative graph views, as in the papers):
    train rows get features computed on the train-period graph only,
    val rows on train+val, test rows on the full graph. A row never sees edges from a later split.
    Watchlist columns (*_wl_*) use past laundering *labels*; see watchlist_features for their guard.
    baseline.py leaves them out unless --watchlist is passed.
    Money-flow columns (flow_*) compare amounts in US dollars; baseline.py uses them only with --flow.

Output: data/processed/<name>_features.parquet  (edge_id, split, is_laundering, features...)
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd

DAY = 24 * 60  # timestamps are in minutes
LABEL_DELAY = DAY  # a laundering label is "known" only 1 day after the payment (investigation time)
PROCESSED = Path("data/processed")
SPLITS = ["train", "val", "test"]


# ---------- generic helpers (all vectorised; no Python loops over 5M rows) ----------

def _keys(group: np.ndarray, t: np.ndarray) -> np.ndarray:
    """Pack (account, minute) into one sortable int64 so one searchsorted handles every account at once."""
    return group.astype(np.int64) * (1 << 32) + t.astype(np.int64)


def window_count(q_group, q_t, ref_sorted_keys, lo, hi):
    """For each query (account, t): how many reference edges of that account fall in [t+lo, t+hi]."""
    left = np.searchsorted(ref_sorted_keys, _keys(q_group, q_t + lo), side="left")
    right = np.searchsorted(ref_sorted_keys, _keys(q_group, q_t + hi), side="right")
    return (right - left).astype(np.float32)


def gap_before(q_group, q_t, ref_sorted_keys, strict: bool):
    """Minutes since the account's previous reference edge (NaN if none). strict=True skips same-minute edges."""
    idx = np.searchsorted(ref_sorted_keys, _keys(q_group, q_t), side="left" if strict else "right") - 1
    ok = idx >= 0
    prev = ref_sorted_keys[np.clip(idx, 0, None)]
    same_acct = ok & ((prev >> 32) == q_group)
    gap = np.full(len(q_t), np.nan, dtype=np.float32)
    gap[same_acct] = (q_t[same_acct] - (prev[same_acct] & 0xFFFFFFFF)).astype(np.float32)
    return gap


def window_sum(q_group, q_t, ref_sorted_keys, ref_cumsum, lo, hi):
    """Like window_count, but adds up the reference edges' values (ref_cumsum = [0, running total...])."""
    left = np.searchsorted(ref_sorted_keys, _keys(q_group, q_t + lo), side="left")
    right = np.searchsorted(ref_sorted_keys, _keys(q_group, q_t + hi), side="right")
    return (ref_cumsum[right] - ref_cumsum[left]).astype(np.float32)


def usd_rates(df: pd.DataFrame) -> dict[str, float]:
    """US dollars per unit of each currency, read off the data's own cross-currency payments into USD.
    Exchange rates are public market data, not labels, so using every split here leaks nothing."""
    x = df[(df["receiving_currency"] == "US Dollar") & (df["payment_currency"] != "US Dollar")]
    r = (x["amount_received"] / x["amount_paid"]).groupby(x["payment_currency"], observed=True).median()
    rates = {"US Dollar": 1.0, **r.to_dict()}
    missing = set(df["payment_currency"].cat.categories) - set(rates)
    assert not missing, f"no USD rate for {missing}"
    return rates


def flow_features(v: pd.DataFrame, src, dst, t) -> dict[str, np.ndarray]:
    """Does money pass through? Compare amounts (in USD) going in and out of the accounts around a payment.
    Layering looks like: an account receives an amount and sends about the same amount on soon after."""
    paid, recv = v["usd_paid"].to_numpy(), v["usd_received"].to_numpy()
    f = {"flow_log_usd": np.log1p(paid).astype(np.float32)}
    # sorted keys + running USD totals of every account's outgoing and incoming payments
    o = np.argsort(_keys(src, t), kind="stable")
    i = np.argsort(_keys(dst, t), kind="stable")
    out_keys, in_keys = _keys(src, t)[o], _keys(dst, t)[i]
    out_cs = np.concatenate([[0.0], np.cumsum(paid[o])])
    in_cs = np.concatenate([[0.0], np.cumsum(recv[i])])
    # amount buckets about 10% wide: "similar amount" = same or neighbouring bucket
    bucket = lambda a: np.clip(np.floor(np.log(np.maximum(a, 1e-4)) / np.log(1.1)) + 100, 1, 510).astype(np.int64)
    b_paid, b_recv = bucket(paid), bucket(recv)
    out_bkeys = np.sort(_keys(src.astype(np.int64) * 512 + b_paid, t))
    in_bkeys = np.sort(_keys(dst.astype(np.int64) * 512 + b_recv, t))
    for w, tag in ((DAY, "1d"), (3 * DAY, "3d")):
        got = window_sum(src, t, in_keys, in_cs, -w, 0)     # USD the sender received just before
        sent = window_sum(dst, t, out_keys, out_cs, 0, w)   # USD the receiver sends on just after
        f[f"flow_src_in_usd_{tag}"] = np.log1p(got)
        f[f"flow_dst_out_usd_{tag}"] = np.log1p(sent)
        f[f"flow_src_passthru_{tag}"] = np.where(got > 0, paid / np.maximum(got, 1e-9), np.nan).astype(np.float32)
        f[f"flow_dst_passthru_{tag}"] = np.where(recv > 0, sent / np.maximum(recv, 1e-9), np.nan).astype(np.float32)
        f[f"flow_src_similar_in_{tag}"] = sum(   # sender received a payment of about this size just before
            window_count(src.astype(np.int64) * 512 + b_paid + d, t, in_bkeys, -w, 0) for d in (-1, 0, 1))
        f[f"flow_dst_similar_out_{tag}"] = sum(  # receiver sends a payment of about this size just after
            window_count(dst.astype(np.int64) * 512 + b_recv + d, t, out_bkeys, 0, w) for d in (-1, 0, 1))
    return f


# ---------- features for one graph view ----------

def view_features(v: pd.DataFrame, n_nodes: int, node_bank: np.ndarray) -> dict[str, np.ndarray]:
    src, dst, t = v["src"].to_numpy(), v["dst"].to_numpy(), v["t"].to_numpy()
    amt = v["amount_paid"].to_numpy()
    log_amt = np.log1p(amt).astype(np.float32)
    f: dict[str, np.ndarray] = {}

    # Edge's own attributes
    f["log_amount_paid"] = log_amt
    f["log_amount_received"] = np.log1p(v["amount_received"].to_numpy()).astype(np.float32)
    f["pay_currency"] = v["payment_currency"].cat.codes.to_numpy().astype(np.float32)
    f["recv_currency"] = v["receiving_currency"].cat.codes.to_numpy().astype(np.float32)
    f["currency_switch"] = (f["pay_currency"] != f["recv_currency"]).astype(np.float32)
    f["payment_format"] = v["payment_format"].cat.codes.to_numpy().astype(np.float32)
    f["self_loop"] = (src == dst).astype(np.float32)
    f["same_bank"] = (node_bank[src] == node_bank[dst]).astype(np.float32)
    f["hour"] = ((t // 60) % 24).astype(np.float32)
    f["round_amount"] = (np.mod(amt, 100) == 0).astype(np.float32)  # structuring often uses round sums

    # Whole-view account statistics (degree = number of transactions touching the account)
    out_deg = np.bincount(src, minlength=n_nodes)
    in_deg = np.bincount(dst, minlength=n_nodes)
    out_amt = np.bincount(src, weights=amt, minlength=n_nodes)
    in_amt = np.bincount(dst, weights=amt, minlength=n_nodes)
    pairs = np.unique(src.astype(np.int64) * n_nodes + dst)
    uniq_out = np.bincount(pairs // n_nodes, minlength=n_nodes)
    uniq_in = np.bincount(pairs % n_nodes, minlength=n_nodes)
    n_formats_out = (v[["src", "payment_format"]].drop_duplicates()["src"].value_counts()
                     .reindex(range(n_nodes), fill_value=0).to_numpy())
    for role, node in (("src", src), ("dst", dst)):
        f[f"{role}_out_deg"] = out_deg[node].astype(np.float32)
        f[f"{role}_in_deg"] = in_deg[node].astype(np.float32)
        f[f"{role}_uniq_out"] = uniq_out[node].astype(np.float32)
        f[f"{role}_uniq_in"] = uniq_in[node].astype(np.float32)
        f[f"{role}_log_out_amt"] = np.log1p(out_amt[node]).astype(np.float32)
        f[f"{role}_log_in_amt"] = np.log1p(in_amt[node]).astype(np.float32)
        f[f"{role}_n_formats_out"] = n_formats_out[node].astype(np.float32)
    # How this payment compares with what the sender usually sends
    f["amt_vs_src_mean"] = (amt / np.maximum(out_amt[src] / np.maximum(out_deg[src], 1), 1e-9)).astype(np.float32)

    # Reverse edge: does money also flow dst -> src? (2-cycles)
    pair_keys, pair_counts = np.unique(src.astype(np.int64) * n_nodes + dst, return_counts=True)
    rev = dst.astype(np.int64) * n_nodes + src
    pos = np.clip(np.searchsorted(pair_keys, rev), 0, len(pair_keys) - 1)
    f["reverse_edges"] = np.where(pair_keys[pos] == rev, pair_counts[pos], 0).astype(np.float32)
    fwd = src.astype(np.int64) * n_nodes + dst
    f["parallel_edges"] = pair_counts[np.searchsorted(pair_keys, fwd)].astype(np.float32)  # multigraph!

    # Time-window counts (fan-out / fan-in / pass-through behaviour)
    out_keys = np.sort(_keys(src, t))  # every account's sending times
    in_keys = np.sort(_keys(dst, t))   # every account's receiving times
    for w, tag in ((DAY // 4, "6h"), (DAY, "1d"), (3 * DAY, "3d")):
        f[f"src_out_{tag}"] = window_count(src, t, out_keys, -w, w)       # fan-out around this payment
        f[f"dst_in_{tag}"] = window_count(dst, t, in_keys, -w, w)         # fan-in around this payment
        f[f"src_in_before_{tag}"] = window_count(src, t, in_keys, -w, 0)  # sender just received money
        f[f"dst_out_after_{tag}"] = window_count(dst, t, out_keys, 0, w)  # receiver passes money on
    f["src_gap_prev_out"] = gap_before(src, t, out_keys, strict=True)
    f["dst_gap_prev_in"] = gap_before(dst, t, in_keys, strict=True)
    f["src_gap_since_in"] = gap_before(src, t, in_keys, strict=False)  # money in -> money out delay
    f.update(flow_features(v, src, dst, t))
    return f


# ---------- watchlist: has this account been caught laundering before? ----------

def watchlist_features(df: pd.DataFrame, split_rank: np.ndarray) -> dict[str, np.ndarray]:
    """Past *confirmed* laundering on the sender / receiver, without peeking at answers we wouldn't have.

    A label counts as known only if (1) the laundering payment is at least LABEL_DELAY old (investigations
    take time) and (2) it lies in an earlier split than the row: val rows see train labels only, test rows
    see train+val labels only. So the model is never scored on a period whose labels it was given.
    """
    src, dst, t = df["src"].to_numpy(), df["dst"].to_numpy(), df["t"].to_numpy()
    bad = df["is_laundering"].to_numpy() == 1
    # Every (account, minute) at which an account took part in laundering, as sender or receiver
    events = np.sort(np.concatenate([_keys(src[bad], t[bad]), _keys(dst[bad], t[bad])]))
    split_start = np.array([t[split_rank == r].min() for r in range(len(SPLITS))])
    cutoff = t - LABEL_DELAY
    later = split_rank > 0
    cutoff[later] = np.minimum(cutoff[later], split_start[split_rank[later]])  # freeze labels at split start
    cutoff = np.maximum(cutoff, 0)  # keys can't hold negative minutes; cutoff 0 simply means "nothing known"

    f = {}
    for role, acct in (("src", src), ("dst", dst)):
        hi = np.searchsorted(events, _keys(acct, cutoff), side="left")   # events strictly before cutoff
        lo = np.searchsorted(events, _keys(acct, np.zeros_like(t)), side="left")
        f[f"{role}_wl_hits"] = (hi - lo).astype(np.float32)
        last = events[np.clip(hi - 1, 0, None)]
        seen = hi > lo
        days = np.full(len(t), np.nan, dtype=np.float32)
        days[seen] = ((t[seen] - (last[seen] & 0xFFFFFFFF)) / DAY).astype(np.float32)
        f[f"{role}_wl_days_since"] = days
    return f


def build(name: str) -> pd.DataFrame:
    cols = ["edge_id", "timestamp", "src", "dst", "amount_paid", "amount_received",
            "payment_currency", "receiving_currency", "payment_format", "is_laundering", "split"]
    df = pd.read_parquet(PROCESSED / f"{name}.parquet", columns=cols)
    acc = pd.read_parquet(PROCESSED / f"{name}_accounts.parquet", columns=["node_id", "bank"])
    node_bank = pd.factorize(acc.sort_values("node_id")["bank"])[0]
    n_nodes = len(acc)
    df["t"] = ((df["timestamp"] - df["timestamp"].min()).dt.total_seconds() // 60).astype(np.int64)
    df = df.drop(columns="timestamp")
    rates = usd_rates(df)
    df["usd_paid"] = df["amount_paid"] * df["payment_currency"].map(rates).astype(float)
    df["usd_received"] = df["amount_received"] * df["receiving_currency"].map(rates).astype(float)
    split_rank = df["split"].cat.codes.to_numpy()  # 0 train, 1 val, 2 test
    wl = pd.DataFrame(watchlist_features(df, split_rank))
    wl.insert(0, "edge_id", df["edge_id"].to_numpy())

    parts = []
    for rank, split in enumerate(SPLITS):
        t0 = time.time()
        view = df[split_rank <= rank].reset_index(drop=True)      # cumulative graph up to this split
        feats = view_features(view, n_nodes, node_bank)
        keep = (view["split"] == split).to_numpy()                 # but only score this split's rows
        part = pd.DataFrame({k: v[keep] for k, v in feats.items()})
        part.insert(0, "is_laundering", view["is_laundering"].to_numpy()[keep])
        part.insert(0, "split", split)
        part.insert(0, "edge_id", view["edge_id"].to_numpy()[keep])
        parts.append(part)
        print(f"{split}: view {len(view):,} edges -> {keep.sum():,} rows, {len(feats)} features "
              f"({time.time() - t0:.0f}s)")
        del view, feats
    out = pd.concat(parts, ignore_index=True).merge(wl, on="edge_id", how="left")
    out["split"] = pd.Categorical(out["split"], categories=SPLITS)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("name", help="HI-Small or LI-Small")
    args = ap.parse_args()
    out = build(args.name)
    path = PROCESSED / f"{args.name}_features.parquet"
    out.to_parquet(path, index=False)
    print(f"saved {out.shape[0]:,} rows x {out.shape[1] - 3} features -> {path}")


if __name__ == "__main__":
    main()
