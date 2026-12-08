# Layerwise: Graph-Based Anti-Money Laundering Detection (IBM AML-Data) — Research & Plan

Nov 29, 2026 · @Vineel

## Overview

**Working name: Layerwise.** "Layering" is the laundering stage where money is bounced through many accounts, and a GNN learns layer by layer. Tagline: *detecting money-laundering patterns in transaction graphs with directed multigraph GNNs.*

Detect money-laundering transactions by treating bank transfers as a graph (accounts are nodes, transactions are edges) and training a graph neural network to flag suspicious edges. Then explain each flag in terms an analyst would recognise, such as "part of a fan-in pattern". IBM's public data and published scores give you a clear target to beat in about 6 weeks.

**Research question:** How close can a student-built GNN get to IBM's published minority-class F1, and can its flags be explained as known laundering patterns?

**Why it's resume-worthy**

- Graph ML is uncommon on student resumes and is used in real fraud, AML and fintech teams.
- You report against published benchmark numbers, so your results are credible and comparable.
- It shows you can handle extreme class imbalance: about 1 laundering transaction in 1,000.
- Explainability lifts it from "trained a model" to "built something an investigator could use".

**How it differs from your earlier fraud work:** typical fraud projects classify each transaction on its own row of features. Here the signal is in the *shape* of money flows across many accounts (cycles, fan-ins, scatter-gathers), which a per-row model can't see. Make that contrast the headline of the README.

## Prior research and benchmarks

On HI-Small, the number to beat is about 63% minority-class F1 from gradient boosting on graph features. Plain GNNs score far lower unless they're adapted to directed multigraphs.

**The two IBM papers**

- [Realistic Synthetic Financial Transactions for AML Models](https://arxiv.org/abs/2306.16424) (Altman et al., NeurIPS 2023): an agent-based simulator calibrated to real transactions, plus the public datasets. Synthetic data has complete labels, whereas real data misses undetected laundering.
- [Provably Powerful GNNs for Directed Multigraphs](https://arxiv.org/abs/2306.11586) (Egressy et al., AAAI 2024): adds port numbering, ego IDs and reverse message passing to standard GNNs. These raise a standard GNN's minority-class F1 by up to 30% on AML and closely match or beat tree-based baselines. Code: [IBM/Multi-GNN](https://github.com/IBM/Multi-GNN).

**Published baselines, minority-class F1 % on a temporal split** ([Altman et al., Table 2](https://arxiv.org/pdf/2306.16424v3))

| Model | HI-Small | LI-Small |
| --- | --- | --- |
| GFP + XGBoost | 63.23 ± 0.17 | 27.30 ± 0.33 |
| GFP + LightGBM | 62.86 ± 0.25 | 20.83 ± 1.50 |
| PNA | 56.77 ± 2.41 | 16.45 ± 1.46 |
| GIN + edge updates | 47.73 ± 7.86 | 20.62 ± 2.41 |
| GIN | 28.70 ± 1.13 | 7.90 ± 2.78 |

GFP = Graph Feature Preprocessor, IBM's tool that mines graph patterns into extra columns for a tree model. LI (low illicit) is much harder than HI (high illicit) because laundering is rarer.

**Newer findings worth using**

- IBM's adapted Multi-GIN raised minority-class F1 on HI-Small from 28.7% (plain GIN) to 57.2%, and reverse message passing and port numbering contributed most ([2026 survey, Table 13](https://arxiv.org/pdf/2609.37155)). Add those two adaptations first.
- MEGA-GNN, which builds on Multi-GNN, reports an average 9.25% minority-class F1 gain on the HI datasets ([same survey](https://arxiv.org/pdf/2609.37155)). Treat it as a stretch goal if you finish early.

## Data

Work on HI-Small (5M transactions) for the whole project, and use LI-Small as the harder second test. The Medium and Large sets won't fit comfortably in 16 GB of RAM as graphs.

| Variant | Days | Accounts | Transactions | Laundering txns | Rate (1 in N) |
| --- | --- | --- | --- | --- | --- |
| HI-Small | 10 | 515K | 5M | 3.6K | 981 |
| LI-Small | 10 | 705K | 7M | 4.0K | 1,942 |
| HI-Medium | 16 | 2,077K | 32M | 35K | 905 |
| LI-Medium | 16 | 2,028K | 31M | 16K | 1,948 |
| HI-Large | 97 | 2,116K | 180M | 223K | 807 |
| LI-Large | 97 | 2,064K | 176M | 100K | 1,750 |

Source: [Altman et al., Table 4](https://arxiv.org/pdf/2306.16424v3). Download from [Kaggle](https://www.kaggle.com/datasets/ealtman2019/ibm-transactions-for-anti-money-laundering-aml) (e.g. `HI-Small_Trans.csv`). The data is licensed CDLA-Sharing-1.0 ([IBM/AML-Data](https://github.com/IBM/AML-Data)).

**Each row is one transaction:** timestamp, sending bank and account, receiving bank and account, amount paid and received, both currencies, payment format (e.g. wire, ACH, cheque, cash, credit card, Bitcoin), and an `Is Laundering` label. Confirm the exact column names when you open the file.

**Eight laundering patterns are injected:** fan-out, fan-in, gather-scatter, scatter-gather, simple cycle, random, bipartite and stack. Kaggle also ships a `*_Patterns.txt` file per variant listing the laundering attempts. Use it for your explainability check: does the model flag whole patterns, or only fragments?

**Count the labels yourself in week 1.** The paper lists 3.6K laundering transactions for HI-Small, but a [Medium walkthrough](https://medium.com/@akumawat_3776/money-laundering-transactions-detection-300ff20c4fab) of the Kaggle file lists 5.1K and measures about 0.10% of rows as laundering. Use the count from your own download in the README.

## Approach and architecture

Build the transaction graph once, score every edge with a tree baseline and a GNN, then explain the GNN's flags.

&#91;embedded content: pipeline · graph, two scorers, explainer\]

1. **Graph builder:** each account (bank + account ID) becomes a node and each transaction a directed edge. Edge features: amount, currency, payment format and timestamp. Multiple edges between the same two accounts are kept, because the graph is a *multigraph*.
2. **Tree baseline:** compute graph features per edge (sender and receiver degrees, fan-in/out within time windows, amount statistics) and train XGBoost with class weights. Aim to land near the published 63%.
3. **GNN:** start with plain GIN in PyG on edge classification, then add the Multi-GNN adaptations one at a time: edge MLPs, reverse message passing, port numbers, ego IDs. Each addition is one row in your ablation table.
4. **Explainer:** for each flagged edge, extract its k-hop neighbourhood, run GNNExplainer, and check the important subgraph against the 8 known pattern shapes using `*_Patterns.txt` as ground truth.
5. **Evaluation:** temporal 60/20/20 split; minority-class F1 with the decision threshold tuned on validation; mean ± std over 3–5 seeds; HI-Small first, LI-Small second.

**Split recipe:** build cumulative graph views. The training graph holds only training-period transactions; the validation graph adds validation-period ones but scores only validation labels; the test graph holds everything but scores only test labels ([example on HI-Small](https://arxiv.org/pdf/2605.06433)).

## Tech stack and laptop setup

HI-Small fits on your OMEN 16 (RTX 4060 8 GB, 16 GB RAM) if you train with mini-batches of neighbour samples rather than loading the full graph onto the GPU.

| Layer | Tool | Notes |
| --- | --- | --- |
| Environment | WSL2 Ubuntu + conda | PyTorch Geometric installs more reliably on Linux; WSL2 works on Windows Home. IBM/Multi-GNN ships an `env.yml` |
| Data | pandas or Polars, parquet | Convert the 5M-row CSV to parquet once; reads get much faster |
| Baselines | XGBoost / LightGBM | Hand-made graph features: in/out degree, fan-in/out counts in time windows, amount statistics |
| Graph ML | PyTorch + PyTorch Geometric | `LinkNeighborLoader` for mini-batching edge classification |
| Reference code | [IBM/Multi-GNN](https://github.com/IBM/Multi-GNN) (Apache 2.0) | GIN, GAT, PNA, RGCN plus the `--emlps`, `--reverse_mp`, `--ego`, `--ports` adaptations |
| Explainability | PyG `GNNExplainer` / Captum, SHAP for trees | Subgraph explanations for each flagged edge |
| Graph view | NetworkX + PyVis | Draw the neighbourhood around a flagged transaction |
| Demo | Streamlit | Pick a flagged transaction and see its score, its subgraph and the matched pattern |
| Tracking | Git + GitHub, optional Weights & Biases | Seeds and configs so F1 is reproducible as mean ± std |

**Reproducing IBM's run:** `python format_kaggle_files.py HI-Small_Trans.csv`, set the path in `data_config.json`, then `python main.py --data Small_HI --model gin --emlps --reverse_mp --ego --ports`.

## Week-by-week plan

Six weeks at about 3–4 hours a day. Long training runs (seeds, ablations) can run overnight. Each phase ends with a logged F1 score, so you always have a result to show even if you stop early.

&#91;embedded content: 6-week roadmap · 4 phases, 3 gates\]

- [ ] **Week 1:** set up WSL2, conda and PyTorch Geometric with CUDA; download HI-Small and LI-Small; convert to parquet; count the laundering labels; build the temporal 60/20/20 split.
- [ ] **Week 2:** engineer graph features and train XGBoost, then log minority-class F1. Build the PyG graph (directed multi-edges, edge features) and set up `LinkNeighborLoader`.
- [ ] **Week 3:** train a plain GIN edge classifier; tune class weights and the threshold; log F1.
- [ ] **Week 4:** add reverse message passing and port numbers first, then edge MLPs and ego IDs; check against an IBM Multi-GNN run; run 3+ seeds per variant overnight; repeat the best model on LI-Small.
- [ ] **Week 5:** GNNExplainer on flagged edges; match explanations to the 8 pattern types; start the Streamlit investigator view.
- [ ] **Week 6:** finish the Streamlit view; write the README with your results beside IBM's; record a 2-minute demo; add resume bullets with real numbers.

## Build plan on your laptop

Build it as seven small steps, each producing one file you can check before moving on. Give each step to Claude Code in VS Code as its own task, along with its "done when" check. Stay on HI-Small and LI-Small; Medium and Large don't fit in 16 GB of RAM.

**One-time setup (WSL2 on Windows Home)**

```bash
# PowerShell (admin), once
wsl --install -d Ubuntu

# C:\Users\<you>\.wslconfig  -> lets WSL use more of your 16 GB
[wsl2]
memory=12GB

# Inside Ubuntu
conda create -n aml python=3.11 -y && conda activate aml
# install PyTorch with CUDA using the command from pytorch.org's selector, then:
pip install torch_geometric pandas pyarrow xgboost scikit-learn shap networkx pyvis streamlit
python -c "import torch; print(torch.cuda.is_available())"   # must print True

# Reference code (optional, for checking numbers)
git clone https://github.com/IBM/Multi-GNN
```

**Repo layout**

```text
graph-aml/
  data/raw/             # HI-Small_Trans.csv, LI-Small_Trans.csv, *_Patterns.txt (git-ignored)
  data/processed/       # parquet + saved graph tensors
  src/prepare.py        # CSV -> parquet, account IDs, temporal 60/20/20 split
  src/features.py       # graph features for the tree baseline
  src/baseline.py       # XGBoost + threshold tuning
  src/graph.py          # build PyG graph (directed multi-edges + edge features)
  src/gnn.py            # GIN / PNA + adaptations behind flags
  src/explain.py        # GNNExplainer + pattern matching
  app/streamlit_app.py  # investigator view
  results/metrics.csv   # one row per run (model, flags, seed, F1)
  README.md
```

**Build order**

| Step | Build | Done when |
| --- | --- | --- |
| 1 | `prepare.py`: load CSV once, save parquet, build temporal split | Laundering rate per split printed; roughly 1 in 1,000 on HI-Small |
| 2 | `features.py` + `baseline.py`: graph features, XGBoost | Minority-class F1 logged; expect somewhere below the published 63% |
| 3 | `graph.py`: PyG graph saved to disk | Edge count matches row count; loads in seconds |
| 4 | `gnn.py`: plain GIN with `LinkNeighborLoader` mini-batches | Trains without running out of memory; F1 logged |
| 5 | `gnn.py`: add `--emlps`, `--reverse_mp`, `--ports`, `--ego` flags one by one | One `metrics.csv` row per combination, 3+ seeds each |
| 6 | `explain.py`: explain flagged edges, match to pattern types | Share of flagged edges inside a known pattern reported |
| 7 | `streamlit_app.py` + README | Demo runs locally; README puts your F1 beside IBM's |

**While running:** keep the laptop plugged in and in performance mode; save graph tensors and model checkpoints so a crash never repeats work; for anything bigger than the Small sets, use a free Kaggle GPU notebook instead.

## Learning track: learn it while you build it

Each week teaches the ML and engineering behind what you build, plus the finance and AML concepts behind the data. You should be able to answer that week's check question before moving on.

| Week | ML and engineering | Finance and AML | Check yourself |
| --- | --- | --- | --- |
| 1 | What the GPU and CUDA do; why WSL2; parquet vs CSV; temporal splits and data leakage | What money laundering is; its 3 stages (placement, layering, integration); accounts, banks, payment formats (wire, ACH, cheque), currencies | Why can't we split the data randomly? |
| 2 | Feature engineering; gradient boosting (XGBoost); class imbalance; precision, recall, F1; graphs, nodes, edges, multigraphs | Laundering patterns: fan-in, fan-out, cycles, structuring ("smurfing"); how banks monitor transactions; why false alarms cost banks money | Why is 99.9% accuracy meaningless here? |
| 3 | Message passing; GIN; embeddings; neighbour sampling and mini-batches; VRAM use; loss weighting; decision thresholds | How alerts are reviewed by investigators; suspicious transaction reports (STRs in India, filed with FIU-IND; SARs in the US) | What does one GNN layer "see" around a transaction? |
| 4 | Why plain GNNs miss patterns; reverse message passing, port numbers, ego IDs; ablations; random seeds and variance | Layering in depth: scatter-gather, gather-scatter, bipartite, stack; money-mule accounts | Which adaptation helped most, and why? |
| 5 | Explainability: GNNExplainer, SHAP, subgraphs | Why regulators expect explainable decisions; India's anti-money-laundering law (PMLA) at a high level | Explain one flagged transaction to a non-technical person |
| 6 | Streamlit apps; reproducibility; writing a results-first README | Synthetic vs real bank data; where AML fits in fintech and bank careers | Give the 2-minute project pitch out loud |

**Teaching instructions for Claude Code.** Save this as `CLAUDE.md` in the root of the `graph-aml/` repo. Claude Code reads it automatically at the start of every session, so it teaches as it builds.

```markdown
# How to work with me on this project

I'm a student learning while building. For every step:

1. Before writing code: explain in plain words what we're about to do and why the project needs it.
2. After writing code: walk me through what each part does and how it affects the system (data flow, RAM, GPU/VRAM, speed, results).
3. Connect it to the finance / anti-money-laundering side whenever it's relevant.
4. Define any jargon the first time it appears, with a simple analogy.
5. End each step with 2 short questions to check my understanding, and wait for my answers before moving on.
6. Keep explanations short by default. If I say "deep dive", go into more detail.

Project plan and build order: see the Layerwise research doc (build plan section).
```

**Cost note:** teaching uses more of your Claude usage than silent building. The "short by default, deep dive on request" rule keeps that in check.

## What to expect: hardware and results

HI-Small fits on 16 GB of RAM and 8 GB of VRAM as long as you train in mini-batches. A realistic target is 55–65% minority-class F1 on HI-Small once the multigraph adaptations are in.

| Item (HI-Small, 5M transactions) | Approx. memory | Where |
| --- | --- | --- |
| Loading the CSV in pandas (peak) | 2–4 GB | RAM |
| Saved graph (edge list + edge features) | \~0.3 GB | RAM / disk |
| GNN training, full graph at once | 6–10+ GB | VRAM: too tight |
| GNN training, mini-batches | 1–3 GB | VRAM: comfortable |

These are estimates, not measurements. If the GPU runs out of memory, halve the batch size or the number of sampled neighbours first. HI-Medium (32M transactions) would push pandas past 16 GB, so stay on the Small sets.

**Expected results** (published reference numbers are in Prior research)

- Plain GNN: about 30–50% F1 on HI-Small.
- With the multigraph adaptations: 55–65%, close to IBM's \~63% XGBoost baseline; IBM's own Multi-GIN reached 57.2%. Matching it counts as a success.
- LI-Small: much lower (published 8–27%), because laundering is half as common. Treat it as the hard bonus test.
- Only \~700 laundering transactions land in the test split, so F1 can swing a few points between runs. Report mean ± std over 3–5 seeds.

## Risks and pitfalls

The classic failure is reporting 99.9% accuracy on data where 99.9% of rows are legitimate. Report minority-class F1 only, like the papers do.

| Risk | Why it matters | What to do |
| --- | --- | --- |
| Accuracy is meaningless | \~1 in 1,000 rows is laundering | Report minority-class F1 (plus PR-AUC); never headline accuracy |
| Random splits leak the future | A pattern's later edges reveal its earlier ones | Use the papers' 60/20/20 temporal split; validation and test graphs may include earlier edges as context |
| RAM limits | Full-graph training on 5M edges can exhaust 16 GB | Mini-batch with neighbour sampling; stay on the Small sets |
| PyG install pain on Windows | CUDA and wheel mismatches waste days | Use WSL2 from day one; pin versions from Multi-GNN's `env.yml` |
| GNN loses to XGBoost | A plain GNN scored 28.7% vs. 63.2% for boosted trees on HI-Small | Expected; the multigraph adaptations close the gap. Report the comparison honestly |
| Synthetic-data caveat | Results may not transfer to real banks | State it as a limitation; IBM's paper argues synthetic data is better for benchmarking because labels are complete |
| Overlap with your fraud project | Interviewers may see it as a repeat | Lead with the graph angle and explainability, not "fraud detection" |

**Also watch for majority-class collapse:** one study found a baseline GNN with focal loss learned to call nearly every transaction legitimate ([source](https://arxiv.org/pdf/2512.24487)). If your F1 comes out near zero, check class weights and tune the decision threshold on validation before changing the model.

## What you'll learn and how to present it

You come out able to talk about graph neural networks, heavy class imbalance and model explainability, three topics that come up often in ML interviews.

**Skills:** building graphs from tabular data; message passing and edge classification in PyTorch Geometric; neighbour-sampled mini-batching; temporal evaluation; handling imbalance (class weights, threshold tuning); GNN and tree explainability; reading and reproducing a research codebase.

**Resume bullets (fill in your real numbers):**

- Built a graph neural network for anti-money-laundering on IBM's 5M-transaction synthetic dataset, reaching X% minority-class F1 vs. 63.2% for the published XGBoost baseline.
- Implemented directed-multigraph GNN adaptations (reverse message passing, port numbering, ego IDs) and ran ablations showing each one's contribution.
- Added explanations that map each flagged transaction to known laundering patterns (fan-in, cycle, scatter-gather), with a Streamlit investigator view.

**Present it with:** a README results table that puts your rows beside IBM's published numbers; one picture of a detected laundering cycle; and a 2-minute demo. Matching IBM's score is fine. The ablation and the explanations are what make the work yours.

## Sources

- [Altman et al., Realistic Synthetic Financial Transactions for AML Models (arXiv 2306.16424)](https://arxiv.org/abs/2306.16424) · [full PDF](https://arxiv.org/pdf/2306.16424v3)
- [Egressy et al., Provably Powerful GNNs for Directed Multigraphs (AAAI 2024)](https://ojs.aaai.org/index.php/AAAI/article/view/29069) · [arXiv 2306.11586](https://arxiv.org/abs/2306.11586)
- [IBM/AML-Data repository](https://github.com/IBM/AML-Data)
- [IBM/Multi-GNN repository](https://github.com/IBM/Multi-GNN)
- [IBM Transactions for AML on Kaggle](https://www.kaggle.com/datasets/ealtman2019/ibm-transactions-for-anti-money-laundering-aml)

* [Explainable and Trustworthy AI for AML, survey of HI-Small studies (arXiv 2609.37155)](https://arxiv.org/pdf/2609.37155)
* [Federated Layer-Wise Exchange for AML (arXiv 2605.06433), temporal split example](https://arxiv.org/pdf/2605.06433)
* [Adaptive Graph Learning for Customer Risk Analytics (arXiv 2512.24487)](https://arxiv.org/pdf/2512.24487)
* [Money laundering transactions detection (Medium walkthrough)](https://medium.com/@akumawat_3776/money-laundering-transactions-detection-300ff20c4fab)
