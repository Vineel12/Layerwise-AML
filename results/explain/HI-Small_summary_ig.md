# Explanations: HI-Small, gin+rmp+ports+emlps+ego, seed 1

## Flags vs ground truth (test period)

- Test transactions: 1,015,882; laundering: 1,798; flagged: 2,204
- Flags that are laundering (precision): 56.1%
- Flags inside a known laundering attempt from Patterns.txt: 55.5%
- Laundering transactions caught (recall): 68.8% | in Patterns.txt: 91.3% | not in Patterns.txt: 3.1%

| Pattern | Test transactions | Recall | Attempts | Whole attempt caught | Partly | Missed |
|---|---|---|---|---|---|---|
| BIPARTITE | 74 | 67.6% | 21 | 57.1% | 42.9% | 0.0% |
| CYCLE | 109 | 87.2% | 25 | 68.0% | 32.0% | 0.0% |
| FAN-IN | 137 | 98.5% | 20 | 90.0% | 10.0% | 0.0% |
| FAN-OUT | 140 | 99.3% | 21 | 95.2% | 0.0% | 4.8% |
| GATHER-SCATTER | 401 | 98.0% | 39 | 87.2% | 12.8% | 0.0% |
| RANDOM | 86 | 80.2% | 17 | 52.9% | 47.1% | 0.0% |
| SCATTER-GATHER | 252 | 96.8% | 23 | 91.3% | 8.7% | 0.0% |
| STACK | 140 | 70.0% | 26 | 42.3% | 53.8% | 3.8% |
| **All** | 1,339 | 91.3% | 192 | 74.0% | 25.0% | 1.0% |

## Integrated Gradients on 300 flagged transactions (top 10 neighbours each)

- Flags explained that are inside a known attempt: 165
- Of their top-10 transactions, share in the SAME attempt: 33.9% (chance level, i.e. share of the sampled neighbourhood in that attempt: 1.9%)
- Same-attempt transactions inside the 2-hop view (median): 6; best possible top-10 share: 59.1%; found 57.4% of what was reachable
- Median model probability on the explained flags: 1.000

Shape guessed from the explanation vs the true pattern (rows = truth):

| True \ guessed | FAN-IN | FAN-OUT | CYCLE | SCATTER-GATHER | GATHER-SCATTER | other | exact | consistent |
|---|---|---|---|---|---|---|---|---|
| BIPARTITE | 0 | 0 | 2 | 0 | 0 | 4 | - | - |
| CYCLE | 4 | 2 | 3 | 0 | 0 | 15 | 12.5% | 12.5% |
| FAN-IN | 13 | 1 | 0 | 0 | 0 | 0 | 92.9% | 92.9% |
| FAN-OUT | 0 | 9 | 1 | 0 | 0 | 5 | 60.0% | 60.0% |
| GATHER-SCATTER | 4 | 29 | 1 | 0 | 1 | 8 | 2.3% | 79.1% |
| RANDOM | 3 | 0 | 0 | 0 | 0 | 7 | - | - |
| SCATTER-GATHER | 16 | 8 | 3 | 0 | 0 | 7 | 0.0% | 70.6% |
| STACK | 2 | 1 | 0 | 0 | 0 | 16 | - | - |

Shape on the 5 edge-visible shapes (130 flags): exact 20.0%, consistent (incl. the visible half of a two-stage pattern) 63.8%. BIPARTITE, STACK and RANDOM have no simple edge signature.
