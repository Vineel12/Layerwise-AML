"""Step 7: investigator view. Pick a flagged transaction, see its score, the evidence the GNN used and the money flow.

Run from the project root (Windows venv or WSL, no GPU needed):
    streamlit run app/streamlit_app.py

Reads only files produced by earlier steps:
    data/processed/<name>.parquet, <name>_accounts.parquet       transactions and account names (step 1)
    results/explain/<name>_scores.parquet                         every test transaction's score (step 6)
    results/explain/<name>_explanations_ig.parquet                top-10 evidence per explained flag (step 6)
    results/explain/<name>_summary_ig.md, results/metrics.csv     scorecards (steps 2-6)
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
from pyvis.network import Network

ROOT = Path(__file__).resolve().parents[1]
PROCESSED = ROOT / "data" / "processed"
EXPLAIN = ROOT / "results" / "explain"
NAME = "HI-Small"  # step 6 was run on HI-Small; LI-Small can be added once explain.py has run on it

TX_COLS = ["edge_id", "timestamp", "src", "dst", "amount_paid", "payment_currency",
           "amount_received", "receiving_currency", "payment_format", "is_laundering"]
SHAPE_TEXT = {
    "FAN-IN": "many accounts paying into one collector account (fan-in), a classic way to pool dirty money",
    "FAN-OUT": "one account spraying money out to many accounts (fan-out), often to break a large sum into "
               "smaller, less visible pieces",
    "CYCLE": "money travelling in a loop back towards where it started (cycle), which makes funds look like "
             "legitimate income",
    "SCATTER-GATHER": "money split across several middle accounts and then collected again (scatter-gather)",
    "GATHER-SCATTER": "money pooled into one account and then sent out again (gather-scatter)",
}


# ---------------- data (cached: loaded once per session, not on every click) ----------------

@st.cache_data(show_spinner="Loading transactions...")
def load_transactions() -> pd.DataFrame:
    tx = pd.read_parquet(PROCESSED / f"{NAME}.parquet", columns=TX_COLS)
    acc = pd.read_parquet(PROCESSED / f"{NAME}_accounts.parquet")
    names = (acc["bank"].astype(str) + " / " + acc["account"].astype(str)).to_numpy()
    tx["from"] = names[tx["src"].to_numpy()]
    tx["to"] = names[tx["dst"].to_numpy()]
    return tx.set_index(tx["edge_id"].rename(None))


@st.cache_data
def load_scores() -> pd.DataFrame:
    sc = pd.read_parquet(EXPLAIN / f"{NAME}_scores.parquet")
    return sc.set_index(sc["edge_id"].rename(None))


@st.cache_data
def load_explanations() -> pd.DataFrame:
    return pd.read_parquet(EXPLAIN / f"{NAME}_explanations_ig.parquet")


@st.cache_data
def load_threshold() -> float:
    m = pd.read_csv(ROOT / "results" / "metrics.csv")
    row = m[(m.dataset == NAME) & (m.model == "gin+rmp+ports+emlps+ego") & (m.seed == 1)]
    return float(row.threshold.iloc[-1])


# ---------------- helpers ----------------

def money(amount: float, cur: str) -> str:
    return f"{amount:,.2f} {cur}"


def describe(target: pd.Series, ev: pd.DataFrame, shape: str) -> str:
    """One plain-English paragraph an investigator could paste into a case note."""
    span = ev["timestamp"].max() - ev["timestamp"].min()
    hours = span.total_seconds() / 3600
    when = f"{hours:.0f} hours" if hours < 48 else f"{hours / 24:.1f} days"
    n_acc = len(set(ev["from"]) | set(ev["to"]))
    text = (f"The model flagged this {target.payment_format} payment of "
            f"{money(target.amount_paid, target.payment_currency)} mainly because of {len(ev)} nearby "
            f"transactions between {n_acc} accounts within {when}. ")
    if shape in SHAPE_TEXT:
        hub_col = "to" if shape in ("FAN-IN", "SCATTER-GATHER") else "from"
        hub = ev[hub_col].value_counts().index[0]
        text += f"Together they look like {SHAPE_TEXT[shape]}; the busiest account is **{hub}**."
    else:
        text += "They don't form one of the simple textbook shapes, so review the graph below."
    return text


def draw(target: pd.Series, ev: pd.DataFrame, context: pd.DataFrame) -> str:
    """Interactive money-flow graph: flagged payment red, evidence orange (thicker = more important)."""
    net = Network(height="540px", width="100%", directed=True, cdn_resources="in_line", bgcolor="#ffffff")
    net.barnes_hut(gravity=-6000, spring_length=140)
    nodes = set(ev["from"]) | set(ev["to"]) | set(context["from"]) | set(context["to"]) | {target["from"], target["to"]}
    for n in nodes:
        is_party = n in (target["from"], target["to"])
        net.add_node(n, label=n, title=n, color="#c0392b" if is_party else "#5d6d7e", size=22 if is_party else 12)

    def tip(r):
        return f"{r.timestamp:%Y-%m-%d %H:%M} | {money(r.amount_paid, r.payment_currency)} | {r.payment_format}"

    for _, r in context.iterrows():
        net.add_edge(r["from"], r["to"], color="#d5d8dc", width=1, title=tip(r))
    top = ev["importance"].max() or 1.0
    for _, r in ev.iterrows():
        net.add_edge(r["from"], r["to"], color="#e67e22", width=1 + 7 * max(r.importance, 0) / top,
                     title=f"evidence #{r['rank']} | " + tip(r))
    net.add_edge(target["from"], target["to"], color="#c0392b", width=6, title="FLAGGED | " + tip(target))
    return net.generate_html()


# ---------------- pages ----------------

def investigate() -> None:
    tx, sc, ex = load_transactions(), load_scores(), load_explanations()
    thr = load_threshold()
    per = ex.drop_duplicates("target").set_index("target")

    with st.sidebar:
        st.header("Pick a flag")
        which = st.radio("Show", ["Explained flags (300 sampled)", "All flags"], index=0)
        outcome = st.radio("Outcome", ["All", "Laundering (true alarm)", "Normal (false alarm)"], index=0)
        flags = sc[sc.flagged]
        if which.startswith("Explained"):
            flags = flags[flags.edge_id.isin(per.index)]
        if outcome.startswith("Laundering"):
            flags = flags[flags.y == 1]
        elif outcome.startswith("Normal"):
            flags = flags[flags.y == 0]
        patterns = sorted(flags.pattern.dropna().unique())
        pat = st.selectbox("Known pattern (ground truth)", ["Any"] + patterns + ["Not in a known pattern"])
        if pat == "Not in a known pattern":
            flags = flags[flags.pattern.isna()]
        elif pat != "Any":
            flags = flags[flags.pattern == pat]
        flags = flags.sort_values("prob", ascending=False)
        st.caption(f"{len(flags):,} flags match")
        if flags.empty:
            st.warning("No flags match these filters.")
            return
        labels = {e: f"#{e} | score {p:.3f}" for e, p in zip(flags.edge_id, flags.prob)}
        eid = st.selectbox("Flagged transaction", list(labels), format_func=labels.get)
        n_ctx = st.slider("Other transactions of the two accounts to show", 0, 60, 20)

    target = tx.loc[eid]
    s = sc.loc[eid]
    c = st.columns([0.9, 1.1, 1.5, 1.2])  # wider cards for the longer values, so nothing is cut off
    c[0].metric("Laundering score", f"{s.prob:.3f}", help=f"Flag threshold {thr:.3f}, tuned on validation weeks")
    c[1].metric("Ground truth", "Laundering" if s.y == 1 else "Normal")
    c[2].metric("Known pattern", s.pattern.capitalize() if isinstance(s.pattern, str) else "None")
    c[3].metric(f"Amount ({target.payment_currency})", f"{target.amount_paid:,.0f}",
                help=money(target.amount_paid, target.payment_currency))
    st.caption(f"{target.timestamp:%Y-%m-%d %H:%M} | {target['from']} -> {target['to']} | {target.payment_format}"
               + ("" if target.payment_currency == target.receiving_currency
                  else f" | received as {money(target.amount_received, target.receiving_currency)}"))

    ev = ex[ex.target == eid].merge(tx, on="edge_id", how="left") if eid in per.index else pd.DataFrame()
    # A few other transactions of the two accounts, closest in time, for context.
    a, b = target.src, target.dst
    near = tx[(tx.src.isin([a, b]) | tx.dst.isin([a, b])) & (tx.edge_id != eid)]
    if not ev.empty:
        near = near[~near.edge_id.isin(ev.edge_id)]
    near = near.iloc[np.argsort(np.abs((near.timestamp - target.timestamp).dt.total_seconds().to_numpy()))[:n_ctx]]

    if ev.empty:
        st.info("No explanation was computed for this flag (step 6 explained a random 300). "
                "The graph shows the accounts' nearest transactions in time.")
    else:
        shape = per.loc[eid, "shape_guess"]
        st.subheader("Why it was flagged")
        st.markdown(describe(target, ev, shape))
        if isinstance(s.pattern, str):
            st.caption(f"Check against ground truth: {int(ev.same_attempt.sum())} of {len(ev)} evidence transactions "
                       f"belong to the same known {s.pattern} attempt.")

    st.subheader("Money flow")
    st.caption("Red: the flagged payment and its two accounts. Orange: evidence the model relied on "
               "(thicker = more important). Grey: other nearby transactions. Hover for details; drag to explore.")
    st.iframe(draw(target, ev if not ev.empty else ev.reindex(columns=["from", "to", "importance"]), near),
                    height=560)

    if not ev.empty:
        st.subheader("Evidence, most important first")
        show = ev.assign(amount=[money(x, y) for x, y in zip(ev.amount_paid, ev.payment_currency)])
        show = show[["rank", "importance", "timestamp", "from", "to", "amount", "payment_format",
                     "is_laundering", "same_attempt"]]
        st.dataframe(show.rename(columns={"is_laundering": "laundering", "same_attempt": "same known attempt"}),
                     hide_index=True, width="stretch")


def scorecard() -> None:
    st.subheader("Ablation: test F1 on HI-Small (mean ± std over 3 seeds)")
    m = pd.read_csv(ROOT / "results" / "metrics.csv")
    m = m[m.dataset == NAME]
    g = m.groupby("model")[["test_f1", "test_precision", "test_recall", "test_pr_auc"]].agg(["mean", "std"])
    order = ["xgboost-edge-only", "xgboost", "xgboost+watchlist", "gin", "gin+rmp", "gin+rmp+ports",
             "gin+rmp+ports+emlps", "gin+rmp+ports+emlps+ego"]
    g = g.reindex([o for o in order if o in g.index])
    table = pd.DataFrame({k: [f"{g.loc[i, (k, 'mean')]:.1f} ± {g.loc[i, (k, 'std')]:.1f}" for i in g.index]
                          for k in ["test_f1", "test_precision", "test_recall", "test_pr_auc"]}, index=g.index)
    st.dataframe(table.rename(columns=lambda c: c.replace("test_", "").replace("_", "-").upper()),
                 width="stretch")
    risk_tiers()
    st.markdown((EXPLAIN / f"{NAME}_summary_ig.md").read_text().split("\n", 2)[2])


def risk_tiers() -> None:
    """Show the High / Medium / Low queues written by src/tiers.py."""
    st.subheader("Risk tiers: what an AML team would actually work")
    path = ROOT / "results" / "tiers" / f"{NAME}_tiers.md"
    if not path.exists():
        st.info(f"Run `python src/tiers.py {NAME}` to create the risk-tier report.")
        return
    st.markdown(
        "- **High (escalate):** both the GNN and XGBoost flag the payment.\n"
        "- **Medium (analyst review):** one model flags it, or it is in either model's top 1% of scores.\n"
        "- **Low (cleared):** everything else.\n\n"
        "Laundering outside the known patterns mostly sits just under the alert line, so the review "
        "queue is where it gets caught.")
    lines = path.read_text(encoding="utf-8").splitlines()[1:]  # drop the report's own title
    st.markdown("\n".join(l.replace("## ", "##### ", 1) if l.startswith("## ") else l for l in lines))


st.set_page_config(page_title="AML investigator", layout="wide")
st.title("Graph-based anti-money-laundering: investigator view")
st.caption(f"{NAME} test weeks | model: GIN + reverse message passing + ports + edge MLPs + ego IDs (seed 1)")
tab1, tab2 = st.tabs(["Investigate a flag", "Model scorecard"])
with tab1:
    investigate()
with tab2:
    scorecard()
