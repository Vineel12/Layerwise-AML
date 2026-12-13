# Graph-based anti-money-laundering on IBM AML-Data

Money laundering hides in the **shape** of money flows, not in single payments: many accounts paying one
collector (fan-in), money split and re-joined (scatter-gather), funds looping back to where they started (cycles).
A model that scores each payment as an isolated row cannot see those shapes. This project treats bank transfers
as a graph (accounts = nodes, payments = directed edges), trains a graph neural network to flag laundering
payments, and explains each flag in terms an investigator recognises.

**The headline in one line:** the same XGBoost model scores **19.5% F1** with only a payment's own fields and
**74.9% F1** once it gets features about the surrounding accounts. Almost all of the signal is in the graph.

## Results

Minority-class F1 on the test weeks (threshold tuned on validation), mean ± std over 3 seeds.

| Model | HI-Small (ours) | HI-Small (IBM paper) | LI-Small (ours) | LI-Small (IBM paper) |
|---|---|---|---|---|
| XGBoost, payment's own fields only | 19.5 ± 0.3 | – | 8.0 ± 0.2 | – |
| XGBoost + 42 graph features (ours) / GFP + XGBoost (IBM) | **74.9 ± 0.5** | 63.2 ± 0.2 | **37.8 ± 1.1** | 27.3 ± 0.3 |
| XGBoost + graph features + account watchlist | 74.4 ± 0.6 | – | 38.5 ± 1.8 | – |
| GIN (plain GNN) | 49.2 ± 10.2 | 28.7 ± 1.1 | – | 7.9 ± 2.8 |
| GIN + all four Multi-GNN adaptations | **61.7 ± 3.0** | 57.2 (Multi-GIN) | 22.8 ± 6.7 | – |

**Caution: our numbers are not directly comparable with the paper.** The Kaggle files differ from the
paper's description:
- **HI-Small:** 5,177 laundering payments over 18 days, against about 3.6K over 10 days in the paper.
- **Split:** our 60/20/20 split by time puts more laundering in the test weeks (1 in 565 payments, against 1 in 1,326 in training).

**Does the split explain the gap? No.** We reran on IBM's own cut (`prepare.py --split ibm`: whole days only,
the cut-day pair closest to 60/20/20; HI-Small gives days 0–5 / 6–7 / 8–17):

| Model (test F1) | HI-Small, our split | HI-Small, IBM split | LI-Small, our split | LI-Small, IBM split |
|---|---|---|---|---|
| XGBoost + 42 graph features | 74.9 ± 0.5 | **76.2 ± 1.0** | 37.8 ± 1.1 | **42.1 ± 0.3** |
| GIN + all four adaptations | 61.7 ± 3.0 | 57.2 ± 5.9 | 22.8 ± 6.7 | – |

On IBM's split XGBoost scores slightly higher, so our lead over the paper's 63.2 comes from the Kaggle data
release, not from how we cut the time line. The GNN lands at 57.2, the paper's Multi-GIN figure, but its
seeds spread widely (55.4 / 52.4 / 63.8), so that match is partly luck.

### Combining the GNN with XGBoost

Both base models learned from the training weeks, so only their validation-week scores are honest. Every
combiner below is therefore trained on the validation weeks only ([`src/stack.py`](src/stack.py)): 4 time blocks,
each scored by a combiner that never saw it, and the F1 cut-off is tuned on those out-of-fold scores.

| Test F1 (PR-AUC), 3 seeds | HI-Small, our split | HI-Small, IBM split |
|---|---|---|
| XGBoost alone | 74.9 ± 0.5 (74.4) | 76.2 ± 1.0 (76.9) |
| GNN alone | 61.5 ± 2.4 (63.6) | 56.8 ± 5.8 (63.9) |
| Rank average (nothing learned) | 64.3 ± 1.5 (73.7) | 60.6 ± 5.7 (76.3) |
| **Blend: logistic regression on both scores** | **75.1 ± 0.9 (76.1)** | **78.0 ± 0.6 (78.8)** |
| Stack: small XGBoost on features + both scores + GNN embedding | 69.9 ± 3.4 (73.9) | 74.6 ± 2.3 (76.3) |

The two-weight blend is the only combiner that beats XGBoost: PR-AUC rises by about 2 points on both splits,
and F1 by 1.8 on IBM's split (within noise on ours). It gives XGBoost roughly 1.5× the GNN's weight. The
richer stack does worse: learning 69 inputs from the validation weeks' ~1,100 laundering cases overfits.
Equal-weight rank averaging lets the weaker GNN drag the ranking down.

### Averaging GNN seeds

Each GNN seed makes different random mistakes, so averaging their scores cancels part of the noise
([`src/ensemble.py`](src/ensemble.py)). No retraining is needed: it reuses the saved scores, and the
F1 cut-off is tuned on validation for the averaged score.

| Test F1 (PR-AUC) | HI-Small, our split | HI-Small, IBM split |
|---|---|---|
| One GNN seed (mean of 3) | 61.5 ± 2.4 (63.6) | 56.8 ± 5.8 (63.9) |
| 2 seeds, log-odds averaged (mean of the 3 pairs) | 64.6 ± 1.8 (71.0) | 63.6 ± 1.4 (70.6) |
| **3 seeds, log-odds averaged** | **64.8 (72.6)** | **66.9 (72.5)** |
| 3 seeds, probabilities averaged | 66.6 (68.4) | 65.9 (68.5) |

Averaging is the first fix that makes the GNN both better and steadier: +3 to +10 F1 and +9 PR-AUC over
one seed. Averaging log-odds gives the higher PR-AUC every time, so it is the default. The GNN ensemble
is still about 10 F1 below XGBoost alone.

Feeding the ensemble into the combiners instead of one GNN seed (`python src/stack.py HI-Small --gnn-ensemble`;
each XGBoost seed is paired with the same 3-seed GNN ensemble):

| Test F1 (PR-AUC), 3 seeds | HI-Small, our split | HI-Small, IBM split |
|---|---|---|
| Blend with one GNN seed (from above) | 75.1 ± 0.9 (76.1 ± 1.0) | 78.0 ± 0.6 (78.8 ± 0.9) |
| **Blend with the GNN ensemble** | **75.8 ± 0.7 (77.1 ± 0.1)** | **78.0 ± 0.9 (79.4 ± 0.1)** |
| Stack with the GNN ensemble | 69.8 ± 4.8 (73.8) | 73.1 ± 2.4 (76.2) |

The blend gains about 1 PR-AUC on our split and 0.6 on IBM's, and its PR-AUC barely moves between seeds
(± 0.1). F1 is +0.7 on ours and level on IBM's, which is within noise. The blend now weighs the two
models about equally (it gave XGBoost about 1.5× the GNN's weight before). The stack still overfits.

### Money-flow features

The original features count payments around a transaction but never compare amounts, and they mix
currencies (one Bitcoin is about $11,900, one yen about $0.009). 13 `flow_` features convert every
amount to US dollars, using exchange rates read off the data's own cross-currency payments. They then ask
whether money passes through: how much the sender received in the last 1 or 3 days, how much the receiver
sends on, the ratio of each to this payment, and how many payments of about the same size (±10–20%)
came in just before or go out just after. They are used only with `--flow`.

| Test F1 (PR-AUC), 3 seeds | HI-Small, our split | HI-Small, IBM split |
|---|---|---|
| XGBoost | 74.9 ± 0.5 (74.4) | 76.2 ± 1.0 (76.9) |
| XGBoost + flow features | 74.8 ± 0.4 (75.3) | 76.3 ± 0.0 (77.2) |
| Blend: XGBoost + GNN ensemble | 75.8 ± 0.7 (77.1) | 78.0 ± 0.9 (79.4) |
| **Blend: XGBoost + flow + GNN ensemble** | **76.6 ± 0.3 (78.2)** | **78.5 ± 0.3 (80.5)** |

On its own, XGBoost gains about 1 PR-AUC on our split, 0.3 on IBM's, and 2 points of validation F1, but
test F1 stays level. In the blend, the gains add up: +0.8 / +0.5 F1 and +1.1 PR-AUC on both splits, with
a smaller spread across seeds. "Similar amount received just before" ranks among XGBoost's 10 most-used
features.

### Ablation: what each graph adaptation adds (HI-Small)

| Model | F1 | Precision | Recall | PR-AUC |
|---|---|---|---|---|
| GIN | 49.2 ± 10.2 | 64.4 | 41.6 | 45.7 |
| + reverse message passing | 58.8 ± 2.3 | 57.6 | 60.2 | 59.1 |
| + port numbers | 53.7 ± 3.5 | 55.8 | 51.8 | 55.4 |
| + edge MLPs | 56.5 ± 6.1 | 50.3 | 65.1 | 62.7 |
| + ego IDs (full model) | **61.7 ± 3.0** | 59.8 | 64.1 | **63.6** |

What each row adds:
- **Reverse message passing** lets each account also learn where its money *went*, not only where it came
  from. It is the largest single gain (+9.6 F1) and also makes results stable across seeds.
- **Port numbers** rank each account's counterparties by first contact. On their own they hurt slightly.
- **Edge MLPs** update each payment's representation from its two accounts. They give the best ranking
  (PR-AUC), but F1 swings between seeds.
- **Ego IDs** mark the two accounts being judged, so the model can notice when money returns to them.
  They fix the edge-MLP instability and give the best GNN.

The GNN still trails our XGBoost by about 13 points. The likely reason is that XGBoost gets time-window
features (counts over 6 hours, 1 day and 3 days, plus time gaps) that the GNN never sees. Feeding those
into the GNN's edges is the obvious next experiment.

### Do the flags match real laundering patterns? (HI-Small, full model)

IBM's `HI-Small_Patterns.txt` lists 370 injected laundering attempts of 8 shapes. We checked the GNN's
2,204 test-week flags against it:

- **55.5% of flags sit inside a known laundering attempt.** Overall precision is 56.1%.
- **Recall is 91.3% on laundering that belongs to a known pattern, but 3.1% on laundering that doesn't.**
  Unpatterned laundering looks like ordinary payments, so a structure-based model can't find it.
- **74% of attempts are caught whole**, 25% partly, and 1% missed.
- **By shape:** fan-in and fan-out are near 99%, while stack (70%) and bipartite (68%) are weakest.

**Explanations.** For each of 300 sampled flags, Integrated Gradients scores how much every neighbouring
payment pushed the model towards "laundering".
- **Accuracy:** 33.9% of each flag's top-10 payments belong to the *same* laundering attempt. Random
  neighbours would give 1.9%, and the best possible is 59%, because only about 6 attempt payments fall
  inside the model's 2-hop view.
- **Shape:** the explanation's shape matches the true one in 64% of cases. That includes seeing one half
  of a two-stage pattern, for example the fan-out half of gather-scatter.
- **Cycles** are rarely explained (12.5%), because they run up to 10 hops and a 2-layer GNN never sees the
  loop close.
- **Integrated Gradients vs GNNExplainer:** IG recovered twice as many correct payments as GNNExplainer
  (57% vs 28% of what was reachable).

### A caught cycle

![A laundering cycle the GNN flagged on every hop](docs/cycle.png)

Over 3.4 days about 50,000 Saudi Riyal moves through 11 accounts by ACH and comes back to A. A model
that judges one payment at a time sees eleven ordinary transfers. The GNN flags every hop with
probability above 0.99. It can't see the whole 11-hop loop with only 2 layers, so it is reacting to
local signs of layering. Each account passes the money on within a day (often within a few hours),
mostly at 48–53K, and every hop is ACH. Redraw it with `python scripts/plot_cycle.py`.

### Laundering outside the known patterns: risk tiers (HI-Small)

Both models learned the textbook patterns, so laundering outside them mostly slips under the alert
line: the GNN flags 3.1% of it and XGBoost 0.7%. But about half of it still ranks in each model's
top 1% of scores, against under 1% of normal payments. So `src/tiers.py` sorts the test payments into
three queues instead of one yes/no alert:

| Tier | Rule | Payments per day | Precision | Known-pattern laundering | Unknown laundering |
|---|---|---|---|---|---|
| High: escalate | both models flag it | 116 | 94.3% | 82.1% | 0% |
| Medium: analyst review | one model flags it, or it is in either model's top 1% | 1,401 | 3.5% | 17.5% | 57.3% |
| Low: cleared | everything else | 100,028 | ~0% | 0.4% | 42.7% |

- **"Both agree" is an almost-clean queue.** Requiring both models gives 94% precision at nearly the
  same F1 as XGBoost alone (74.2 vs 74.9).
- **The review queue catches 57% of the unknown laundering**, against 3% under the single alert line.
  It costs about 1,400 reviews a day at 3.5% precision.
- **The account watchlist adds little.** Past confirmed laundering on an account is visible only with a
  1-day investigation delay, and it is frozen at each split boundary, so the test weeks only see
  train+validation labels. It touches 33% of unknown cases against 12% of normal ones. As an XGBoost
  feature it leaves F1 within noise (74.4 vs 74.9 on HI, 38.5 vs 37.8 on LI). As an escalation rule
  (watchlisted and top 5% goes to review), it lifts unknown coverage from 57% to 70% but triples the
  queue to about 4,700 a day.

Full tables: `results/tiers/HI-Small_tiers.md`.

## Investigator view

```
bash scripts/run_app.sh        # from WSL, then open http://localhost:8501 in any browser
```

On Windows, Smart App Control can block pyarrow's parquet library, so the app runs in WSL. WSL shares
`localhost` with Windows, so a Windows browser opens it as usual.

What it shows:
- **Investigate a flag:** pick a flagged payment and see its score, the ground truth and a plain-English
  reason, e.g. "looks like one account spraying money out to many accounts (fan-out)". It also shows the
  ten payments the model relied on and an interactive money-flow graph.
- **Model scorecard:** the ablation table and the pattern checks above.

The app reads only the files produced by the pipeline, so it needs no GPU.

## How to reproduce

The data is the Kaggle dataset
[IBM Transactions for Anti Money Laundering](https://www.kaggle.com/datasets/ealtman2019/ibm-transactions-for-anti-money-laundering-aml).
Download `HI-Small_Trans.csv`, `HI-Small_Patterns.txt`, `LI-Small_Trans.csv` and `LI-Small_Patterns.txt`
into `data/raw/`.

| Step | Command | Runs on | Time |
|---|---|---|---|
| 1. Clean data and split by time | `python src/prepare.py data/raw/HI-Small_Trans.csv` | Windows or WSL | ~1 min |
| 2. Graph features + XGBoost | `python src/features.py HI-Small` then `python src/baseline.py HI-Small --seeds 0 1 2` | Windows or WSL (GPU) | – |
| 3. Build the PyG graph | `python src/graph.py HI-Small` | WSL | ~1 min |
| 4–5. GNN ablation | `bash scripts/run_ablation.sh HI-Small` | WSL + GPU | ~8 h |
| 6. Explain flags | `python src/explain.py HI-Small` | WSL + GPU | ~3 min |
| 6b. Risk tiers | `python src/baseline.py HI-Small --seeds 0 --save-preds --no-log` then `python src/tiers.py HI-Small` | WSL | ~1 min |
| 6c. Combine GNN + XGBoost | `python src/baseline.py HI-Small --seeds 0 1 2 --save-preds --no-log`, `python src/score_gnn.py HI-Small`, then `python src/stack.py HI-Small` | WSL + GPU | ~10 min |
| 6d. Average GNN seeds | `python src/ensemble.py HI-Small`, then `python src/stack.py HI-Small --gnn-ensemble` (after 6c) | WSL + GPU | ~5 min |
| 6e. Money-flow features | `python src/features.py HI-Small`, `python src/baseline.py HI-Small --seeds 0 1 2 --flow --save-preds`, then `python src/stack.py HI-Small --xgb xgboost+flow --gnn-ensemble` | WSL + GPU | ~10 min |
| 7. Investigator view | `bash scripts/run_app.sh` | WSL (browser on Windows) | – |

**Setup notes:**
- GNN work runs in WSL2 Ubuntu. Run `bash scripts/setup_wsl.sh` to create the `aml` conda env with
  PyTorch, PyG and pyg-lib.
- Hardware used: RTX 4060 laptop GPU (8 GB) and 16 GB RAM. The GNN trains on neighbour-sampled
  mini-batches (`LinkNeighborLoader`) and peaks at about 4 GB of VRAM.
- Metrics from every run are appended to `results/metrics.csv`.

## Project layout

```
src/prepare.py     raw CSV -> parquet, account ids, temporal 60/20/20 split (--split ibm: IBM's day cut)
src/features.py    42 per-payment graph features (degrees, time-window fan-in/out, gaps, ...)
                   + 4 watchlist features (past confirmed laundering, delayed and frozen per split)
                   + 13 money-flow features (USD amounts passing through accounts, --flow)
src/baseline.py    XGBoost baseline with validation-tuned threshold
src/graph.py       PyTorch Geometric graph + cumulative train / val / test views (no leakage)
src/gnn.py         GIN with reverse message passing, ports, edge MLPs and ego IDs
src/explain.py     scoring, pattern checks, Integrated Gradients / GNNExplainer
src/tiers.py       High / Medium / Low risk queues from both models + the account watchlist
src/score_gnn.py   saves GNN val/test scores + 25-number embeddings per payment
src/stack.py       combines GNN and XGBoost, trained on the validation weeks only
src/ensemble.py    averages several GNN seeds' scores
src/metrics.py     threshold tuning and metric logging
app/               Streamlit investigator view
scripts/           WSL setup, GPU check, ablation runner, app launcher, README cycle figure
results/           metrics.csv, run logs, explanation outputs, risk tiers
```

## Limitations and next steps

- **Synthetic data.** IBM's simulator injects textbook patterns. Real launderers adapt, and the 3.1%
  recall on unpatterned laundering shows the blind spot. XGBoost does no better (0.7%), and averaging
  the two models only moves about 6% of unpatterned cases into the top 0.2% of scores. The risk tiers
  above recover 57% of it, but only by paying for a large review queue.
- **GNN seeds vary a lot.** On IBM's split the three GNN seeds score 52.4–63.8; two stopped at epoch 6.
  Two fixes didn't remove the swings. Halving the learning rate on plateaus (`--lr-plateau`) lowered test
  F1 on both seeds tried. Picking the epoch by validation PR-AUC (`--select-on prauc`) cut the spread to
  58.8 ± 1.5 F1 / 64.1 ± 1.2 PR-AUC, but lowered mean F1 by 2.9. Averaging the three seeds' scores
  works best (see "Averaging GNN seeds"), at the cost of training and running three models.
- **LI-Small GNN is undertrained.** Two of three seeds were still improving at the 20-epoch cap
  (test F1 17.5 / 20.5 / 30.3), so more epochs may close part of the gap to XGBoost.
- **Two hops only.** A 2-layer GNN sees two hops, so long cycles are caught from indirect clues rather
  than seen. More layers would help at a VRAM cost.
- **Hybrid model:** give the GNN the time-window features that make XGBoost strong.
