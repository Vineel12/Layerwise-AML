# Risk tiers — HI-Small test weeks (10.0 days, 1,015,882 payments)

GNN: full model (seed 1). XGBoost: `xgboost` (seed 0). Medium = one model flags, or top 1% of either score.
Columns: share of all known-pattern / unknown laundering that lands in each tier.

## Without the watchlist rule

| Tier   |   Payments |   Per day |   Precision % |   Known-pattern laundering % |   Unknown laundering % |
|:-------|-----------:|----------:|--------------:|-----------------------------:|-----------------------:|
| High   |      1,165 |       116 |          94.3 |                         82.1 |                      0 |
| Medium |     14,017 |     1,401 |           3.5 |                         17.5 |                   57.3 |
| Low    |  1,000,700 |   100,028 |             0 |                          0.4 |                   42.7 |

## With the watchlist rule (watchlisted + top 5% -> Medium)

| Tier   |   Payments |   Per day |   Precision % |   Known-pattern laundering % |   Unknown laundering % |
|:-------|-----------:|----------:|--------------:|-----------------------------:|-----------------------:|
| High   |      1,165 |       116 |          94.3 |                         82.1 |                      0 |
| Medium |     46,601 |     4,658 |           1.2 |                         17.5 |                   69.5 |
| Low    |    968,116 |    96,771 |             0 |                          0.4 |                   30.5 |

Watchlisted payments: normal 11.7%, known-pattern 39.2%, unknown 32.9%.
