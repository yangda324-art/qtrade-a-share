# Fixed Reversal Portfolio Cost Diagnostic

Status: `exploratory_unverified_adjustment_and_execution`. NOT an executable-profit claim.
Reserved test evaluated: false. All figures use unverified frozen qfq inputs.

| Period | Cost per gross notional | Strategy | Equal weight | Relative wealth | Strategy MDD | Gross turnover sum |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| train | 0 bp | 37.11% | 18.94% | 15.28% | -29.28% | 146.21x |
| train | 10 bp | 18.45% | 18.53% | -0.06% | -31.59% | 146.21x |
| train | 30 bp | -11.67% | 17.70% | -24.95% | -37.56% | 146.21x |
| validation | 0 bp | -1.12% | 1.52% | -2.60% | -13.81% | 37.26x |
| validation | 10 bp | -4.74% | 1.37% | -6.02% | -14.22% | 37.26x |
| validation | 30 bp | -11.60% | 1.05% | -12.52% | -15.66% | 37.26x |

## Assumptions

- Prior-close ret_5 ranking, hypothetical next-session adjusted-open entry; no same-close fill.
- Select ceil(universe_size * 0.2), tie broken by symbol. Not identical to tied daily quantile buckets.
- Hold adjusted-price units between rebalances; weights drift. No free daily equal-weight reset.
- Both portfolios start afresh in each split; validation may warm up from training history.
- All prices must exist on the shared calendar with positive volume. Abort on any gap; never drop stocks using future availability.
- 0bp is frictionless reference, 10bp and 30bp are hypothetical all-in sensitivity assumptions per gross buy/sell notional, not broker fee schedules.
- Cost is deducted proportionally before the holding return, not an exact share/cash commission ledger.
- Positions are marked at final available open, not liquidated; terminal sale cost is excluded for both portfolios.
- The equal-weight reference is not a market index; cash reference earns zero. Sharpe/Sortino use the engine's assumed 2% annual risk-free rate and 252 sessions.
- No intraday round trips; holdings change only every five sessions. No complete T+1 lot ledger, board lots, minimum commissions, historical tax schedule, ST/IPO/price-limit queue or market impact simulation.
- qfq prices are not raw executable or point-in-time total-return prices. Adjustment remains unverified for the universe.
- Tradeability is deliberately not inferred from adjusted-price gaps. This is not a tradability-approved strategy backtest.
- No reserved-test evaluation, parameter optimization, direction change, phase selection or paid LLM calls.

Trade count / trade win rate are unavailable (no fill ledger), not zero.
