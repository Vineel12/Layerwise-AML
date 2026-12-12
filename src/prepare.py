"""Step 1: raw IBM AML CSV -> clean parquet with account IDs and a temporal 60/20/20 split.

Usage:
    python src/prepare.py data/raw/HI-Small_Trans.csv
    python src/prepare.py data/raw/LI-Small_Trans.csv
    python src/prepare.py data/raw/HI-Small_Trans.csv --split ibm   # IBM Multi-GNN's day split -> HI-Small-ibm

Outputs (in data/processed/):
    <name>.parquet           one row per transaction, sorted by time, with src/dst node ids and split
    <name>_accounts.parquet  node id -> (bank, account) lookup
"""
from __future__ import annotations

import argparse
import itertools
from pathlib import Path

import numpy as np
import pandas as pd

# Raw column names in the Kaggle files. The file has two columns called "Account";
# pandas renames the second one to "Account.1".
RAW_TO_CLEAN = {
    "Timestamp": "timestamp",
    "From Bank": "from_bank",
    "Account": "from_account",
    "To Bank": "to_bank",
    "Account.1": "to_account",
    "Amount Received": "amount_received",
    "Receiving Currency": "receiving_currency",
    "Amount Paid": "amount_paid",
    "Payment Currency": "payment_currency",
    "Payment Format": "payment_format",
    "Is Laundering": "is_laundering",
}

SPLIT_FRACTIONS = (0.6, 0.2, 0.2)  # train / val / test, by time
SPLIT_NAMES = np.array(["train", "val", "test"])


def load_csv(path: Path) -> pd.DataFrame:
    df = pd.read_csv(
        path,
        dtype={"From Bank": str, "To Bank": str, "Account": str, "Account.1": str},
        engine="pyarrow" if _has_pyarrow() else "c",
    )
    # pyarrow engine keeps duplicate headers as "Account" twice; normalise to "Account.1".
    cols = list(df.columns)
    if cols.count("Account") == 2:
        cols[len(cols) - 1 - cols[::-1].index("Account")] = "Account.1"
        df.columns = cols
    missing = set(RAW_TO_CLEAN) - set(df.columns)
    if missing:
        raise ValueError(f"Unexpected columns. Missing {sorted(missing)}; found {list(df.columns)}")
    return df.rename(columns=RAW_TO_CLEAN)[list(RAW_TO_CLEAN.values())]


def _has_pyarrow() -> bool:
    try:
        import pyarrow  # noqa: F401
        return True
    except ImportError:
        return False


def add_node_ids(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """An account is identified by (bank, account): the same account number can exist at two banks."""
    src_key = df["from_bank"].astype(str) + "_" + df["from_account"].astype(str)
    dst_key = df["to_bank"].astype(str) + "_" + df["to_account"].astype(str)
    codes, uniques = pd.factorize(pd.concat([src_key, dst_key], ignore_index=True))
    n = len(df)
    df["src"] = codes[:n].astype(np.int64)
    df["dst"] = codes[n:].astype(np.int64)
    accounts = pd.DataFrame({"node_id": np.arange(len(uniques)), "key": uniques})
    accounts[["bank", "account"]] = accounts["key"].str.split("_", n=1, expand=True)
    return df, accounts.drop(columns="key")


def add_temporal_split(df: pd.DataFrame) -> pd.DataFrame:
    """Cut by time at the 60% and 80% transaction marks. Rows sharing a timestamp stay in one split."""
    df = df.sort_values("timestamp", kind="stable").reset_index(drop=True)
    n = len(df)
    t_val = df["timestamp"].iloc[int(n * SPLIT_FRACTIONS[0])]
    t_test = df["timestamp"].iloc[int(n * (SPLIT_FRACTIONS[0] + SPLIT_FRACTIONS[1]))]
    split_idx = (df["timestamp"] >= t_val).astype(int) + (df["timestamp"] >= t_test).astype(int)
    df["split"] = pd.Categorical(SPLIT_NAMES[split_idx.to_numpy()], categories=list(SPLIT_NAMES))
    return df


def add_ibm_day_split(df: pd.DataFrame) -> pd.DataFrame:
    """IBM Multi-GNN's split: cut only at day boundaries (days counted from the first payment).

    Tries every pair of cut days and keeps the one whose train/val/test shares are closest to 60/20/20
    (smallest worst-case relative error), as in Multi-GNN's data_loading.py.
    """
    df = df.sort_values("timestamp", kind="stable").reset_index(drop=True)
    day = ((df["timestamp"] - df["timestamp"].min()).dt.total_seconds() // 86400).astype(int).to_numpy()
    per_day = np.bincount(day)
    best, best_err = None, np.inf
    for i, j in itertools.combinations(range(len(per_day)), 2):
        sizes = np.array([per_day[:i].sum(), per_day[i:j].sum(), per_day[j:].sum()])
        err = np.max(np.abs(sizes / sizes.sum() - SPLIT_FRACTIONS) / SPLIT_FRACTIONS)
        if err < best_err:
            best, best_err = (i, j), err
    i, j = best
    split_idx = (day >= i).astype(int) + (day >= j).astype(int)
    df["split"] = pd.Categorical(SPLIT_NAMES[split_idx], categories=list(SPLIT_NAMES))
    print(f"IBM day split: train days 0-{i - 1}, val {i}-{j - 1}, test {j}-{len(per_day) - 1} "
          f"(worst share error {best_err:.1%})")
    return df


def clean_types(df: pd.DataFrame) -> pd.DataFrame:
    df["timestamp"] = pd.to_datetime(df["timestamp"], format="%Y/%m/%d %H:%M")
    for col in ["receiving_currency", "payment_currency", "payment_format"]:
        df[col] = df[col].astype("category")
    df["is_laundering"] = df["is_laundering"].astype(np.int8)
    return df


def report(df: pd.DataFrame, accounts: pd.DataFrame) -> None:
    pos = int(df["is_laundering"].sum())
    print(f"rows: {len(df):,} | accounts: {len(accounts):,} | laundering: {pos:,} "
          f"(1 in {len(df) / max(pos, 1):,.0f})")
    print(f"time range: {df['timestamp'].min()} -> {df['timestamp'].max()}")
    print(f"{'split':<6} {'rows':>11} {'laundering':>11} {'rate 1 in N':>12}  time range")
    for name, g in df.groupby("split", observed=True):
        p = int(g["is_laundering"].sum())
        print(f"{name:<6} {len(g):>11,} {p:>11,} {len(g) / max(p, 1):>12,.0f}  "
              f"{g['timestamp'].min()} -> {g['timestamp'].max()}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("csv", type=Path, help="e.g. data/raw/HI-Small_Trans.csv")
    ap.add_argument("--out-dir", type=Path, default=Path("data/processed"))
    ap.add_argument("--split", choices=["time", "ibm"], default="time",
                    help="time: cut at the 60%%/80%% payment marks (default); ibm: IBM's whole-day cut, "
                         "saved as <name>-ibm so both versions can coexist")
    args = ap.parse_args()

    name = args.csv.stem.removesuffix("_Trans")  # HI-Small_Trans -> HI-Small
    df = clean_types(load_csv(args.csv))
    if args.split == "ibm":
        df = add_ibm_day_split(df)
        name += "-ibm"
    else:
        df = add_temporal_split(df)
    df, accounts = add_node_ids(df)
    df.insert(0, "edge_id", np.arange(len(df), dtype=np.int64))

    args.out_dir.mkdir(parents=True, exist_ok=True)
    df.to_parquet(args.out_dir / f"{name}.parquet", index=False)
    accounts.to_parquet(args.out_dir / f"{name}_accounts.parquet", index=False)
    report(df, accounts)
    print(f"saved -> {args.out_dir / f'{name}.parquet'}")


if __name__ == "__main__":
    main()
