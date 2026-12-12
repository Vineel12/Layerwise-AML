# Risk tiers — HI-Small test weeks (10.0 days, 1,015,882 payments)

GNN: full model (seed 1). XGBoost: `xgboost+watchlist` (seed 0). Medium = one model flags, or top 1% of either score.
Columns: share of all known-pattern / unknown laundering that lands in each tier.

## Without the watchlist rule

| Tier   |   Payments |   Per day |   Precision % |   Known-pattern laundering % |   Unknown laundering % |
|:-------|-----------:|----------:|--------------:|-----------------------------:|-----------------------:|
| High   |      1,154 |       115 |          94.6 |                         81.5 |                    0.2 |
| Medium |     14,046 |     1,404 |           3.6 |                         18.1 |                   57.5 |
| Low    |  1,000,682 |   100,027 |             0 |                          0.4 |                   42.3 |

## With the watchlist rule (watchlisted + top 5% -> Medium)

| Tier   |   Payments |   Per day |   Precision % |   Known-pattern laundering % |   Unknown laundering % |
|:-------|-----------:|----------:|--------------:|-----------------------------:|-----------------------:|
| High   |      1,154 |       115 |          94.6 |                         81.5 |                    0.2 |
| Medium |     45,740 |     4,572 |           1.2 |                         18.1 |                   68.6 |
| Low    |    968,988 |    96,858 |             0 |                          0.4 |                   31.2 |

Watchlisted payments: normal 11.7%, known-pattern 39.2%, unknown 32.9%.
