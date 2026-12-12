# Short-Term Reversal V1: Training / Validation Diagnostics

Exploratory prediction diagnostics only. Not a trading backtest or profitability claim.

- Symbols: 21; sessions: 601
- Last evaluated date: 2025-06-30
- Primary horizon: 5 sessions; secondary: 1 session (not used for selection).
- Reserved test: NOT evaluated. Adjustment basis: NOT independently verified.

| Horizon | Period | Rank IC | IC | Rank IC std | Positive IC days | Top-Bottom label return | IC days | Group days |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | train | 0.0127 | 0.0101 | 0.3069 | 52.301% | 0.007% | 478 | 478 |
| 1 | validation | 0.0382 | 0.0293 | 0.3018 | 56.897% | 0.051% | 116 | 116 |
| 5 | train | 0.0047 | 0.0155 | 0.2963 | 48.312% | 0.284% | 474 | 474 |
| 5 | validation | -0.0174 | -0.0051 | 0.2440 | 45.536% | -0.255% | 112 | 112 |

## Primary-Horizon Group Returns

| Period | G1 | G2 | G3 | G4 | G5 |
| --- | ---: | ---: | ---: | ---: | ---: |
| train | 0.034% | 0.201% | 0.203% | 0.247% | 0.318% |
| validation | 0.403% | 0.381% | 0.136% | 0.211% | 0.148% |

## Primary-Horizon Stability

| Period | Quarter | Mean Rank IC |
| --- | --- | ---: |
| train | 2023Q1 | -0.0493 |
| train | 2023Q2 | 0.0348 |
| train | 2023Q3 | -0.0253 |
| train | 2023Q4 | -0.0340 |
| train | 2024Q1 | -0.0040 |
| train | 2024Q2 | -0.0160 |
| train | 2024Q3 | 0.0454 |
| train | 2024Q4 | 0.0849 |
| validation | 2025Q1 | -0.0824 |
| validation | 2025Q2 | 0.0501 |

## Coverage

| Horizon | Period | Potential rows | Warm-up / missing features | Boundary excluded | Missing labels | Scored |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 1 | train | 10164 | 105 | 21 | 0 | 10038 |
| 1 | validation | 2457 | 0 | 21 | 0 | 2436 |
| 5 | train | 10164 | 105 | 105 | 0 | 9954 |
| 5 | validation | 2457 | 0 | 105 | 0 | 2352 |

## Limitations

- Fixed availability universe, not point-in-time index membership; selection/survivorship bias remains.
- Frozen qfq cache is not independently verified against corporate actions or raw prices.
- Forward close returns are prediction labels, not executable PnL; no costs, fills, or short selling assumed.
- Overlapping 5-session labels are dependent; no iid significance or profitability claim is made.
- Missing labels can condition diagnostic coverage; future availability must never drive historical orders.
- Reserved test metrics are not computed. Prior use of those dates in older experiments is unknown.
