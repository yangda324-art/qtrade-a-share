# Corporate actions and backtest readiness

Reviewed 2026-11-06 UTC (2026-11-05 in Vancouver).

## Result

The frozen 100-stock, 2020-2024 cohort contains 118,103 raw daily rows.
Event collection and offline reconciliation ran. **The strategy itself did not
run. No return, Sharpe, drawdown, or other performance result was generated.**
The backtest preflight exits with code 2, before execution, because unresolved
event evidence and missing execution-accounting support make the existing
engines unsuitable for this raw-price cohort. This is a blocked preflight, not
a successful backtest, not zero performance, and not evidence against the signal.

## Evidence collected

- Sina: responses archived for all 100 securities; 331 implemented distributions
  within 2020-2024; no rights issues reported in those tables. Absence from a
  vendor table is not an exchange-certified statement of completeness.
- BaoStock: five explicit operation-year queries for each of the same 100
  securities, using the already downloaded, fingerprint-verified 0.9.4 wheel.
  No package was installed into the application environment.
- 96 securities and 307 distributions passed the secondary-source comparison.
  Payment and bonus-share listing dates are retained where supplied, never
  inferred from the ex-date. Blank secondary values do not become zeros: where
  Sina explicitly reports zero and BaoStock is blank, this remains a warning.
- Four securities have duplicate operation-date rows in BaoStock. They remain
  blocked, with both original rows preserved; no dividend is counted twice:
  `sh.601688` 2024-10-25, `sz.000651` 2020-11-12, `sz.000672` 2021-05-31,
  `sz.002772` 2021-05-20. Some duplicates contain missing fields or different
  explanatory text. A documented reconciliation rule is still required.
- Sixteen raw preclose/reference-price differences exceeded the diagnostic
  tolerance of CNY 0.015. One has a primary-source explanation; fifteen still
  need notice-level review. These are review items, not automatically bad prices.

The Gree 2021 distribution illustrates why actual entitlements and reference
adjustments must be separate: the dividend was CNY 3 per eligible share, while
the reference-price deduction was CNY 2.784787 because repurchase-account shares
did not participate. The notice formula reconciles the raw reference price;
it does not change the investor's cash entitlement.
[Issuer notice 2021-053, pages 1-3](https://static.cninfo.com.cn/finalpage/2021-08-14/1210747699.PDF).

All provider data were obtained retrospectively. Agreement between two secondary
providers is not certified point-in-time data, nor proof that every corporate
action is complete. Primary notice spot checks are indexed in
`action_review_v1.json`; their URLs are evidence references, not archived PDF hashes.

## Abnormal record and delisting

`sz.002336`, 2020-06-17: vendor status is suspended, volume is 1,118,342,
and amount is zero. The issuer explicitly announced a full-day suspension.
The row remains unchanged and the offline execution-eligibility check rejects
it. It is not changed into a zero-volume observation or an executable candle.
[Issuer notice 2020-033, page 1](https://disc.static.szse.cn/download/disc/disk02/finalpage/2020-06-17/15b3e189-9705-47b5-9522-ae678b62bc79.PDF).

All seven previously reviewed delisted securities remain in the cohort. The new
pure safety check preserves held quantity, makes no synthetic cash entry, and
marks post-delisting value as an unresolved claim. It does not use future
delisting knowledge to exclude the security beforehand. Missing or suspended
bars are not sale opportunities; terminal proceeds are neither assumed zero nor
assumed equal to last close. Synthetic unit tests cover these cases; they are
not actual simulated strategy holdings.

These are **new offline checks**, not modifications to the existing UI,
PaperBroker, or BacktestEngine. The current engine still lacks record-date
entitlements, payable dates, bonus-share availability, and unresolved delisted
claim accounting. Its single current fee schedule also cannot represent the
whole 2020-2024 period. The old V1 qfq weight diagnostic is not a replacement
for those missing capabilities.

## Output and reproduction

Final source bundles:

- `actions_2026-11-06_retry1/`: 100 Sina responses, 331 events, no collection errors.
- `dividends_2026-11-06_retry1/`: 100 BaoStock responses; four duplicate-date validation errors.
- `event_audit_2026-11-06/audit.json`: 19 data blockers, per-event comparisons,
  halt evidence, seven listing-end reviews, input/code fingerprints.
- `event_audit_2026-11-06/backtest_preflight.json`: the same 19 blockers plus the
  missing V2 accounting capability; `strategy_executed=false`, `performance=null`.

Earlier collection attempts remain available. The first dividend attempt failed
on a Python module-path collision before network requests. The corrected module
entry point is tested. Sina retries reused verified archives and fetched only
previously unavailable securities. No successful response was silently replaced.

From the project root, choose a **new**, nonexistent output directory:

```sh
.venv/bin/python scripts/review_research_events.py \
  --normalized research/short_term_reversal_v2/normalization_v1 \
  --actions research/short_term_reversal_v2/actions_2026-11-06_retry1 \
  --dividends research/short_term_reversal_v2/dividends_2026-11-06_retry1 \
  --notices research/short_term_reversal_v2/action_review_v1.json \
  --output /tmp/qtrade-event-review-new
```

This command is offline, checks archived fingerprints, and exits 2 for the
current unresolved preflight. It cannot submit an order or invoke an LLM.

## Resources and validation

- Collection used one worker at a time, with 25/35-second per-stock deadlines,
  bounded responses, a 10-minute batch deadline, and a failure circuit breaker.
- BaoStock batch: 404.988 seconds; parent peak RSS 100.81 MiB, child peak RSS
  106.58 MiB. These are separate process peaks, not a measured simultaneous sum.
- Offline audit: 1.208 seconds; peak RSS 134.45 MiB. No parameter grid, expanded
  universe, intraday history, or deep-learning training was run.
- All 560 tests passed in 30.66 seconds, including 29 new event/safety tests.
  Tests used temporary data/config/log/database paths, including at import time.
- `ruff check .`, compileall for source/tests/scripts, and `git diff --check` passed.
- All 762 pre-existing protected research/data/log/config files retained their
  original SHA-256 fingerprints. No DeepSeek calls, real orders, or live UI changes.
- Format and mypy checks were not run; they are non-gating per AGENTS.md.
  No live-market/UI test was needed for these isolated offline additions.

New implementation files: `src/qtrade/data/research_actions.py`,
`src/qtrade/data/research_dividends.py`, `src/qtrade/data/research_event_review.py`,
`src/qtrade/backtest/research_safety.py`, `scripts/collect_research_actions.py`,
`scripts/collect_research_dividends.py`, `scripts/review_research_events.py`, and
`tests/test_research_actions.py`. New research bundles, notice index, and this
report are separate from the prior frozen data and V1 results. Unrelated existing
worktree changes were left alone.

## Remaining work before strategy execution

1. Resolve the four duplicate-date groups without double-counting or silently
   choosing contradictory rows; review the fifteen differential reference-price
   events against issuer implementation notices.
2. Add a tested historical ledger for record-date entitlements, cash payment,
   bonus-share listing, fractional-share policy, dividend taxes or an explicit
   pre-tax research scope, and unpriced delisted claims. Carry forward an unknown
   claim, not a fabricated sale or a precise NAV based on an unverified recovery.
3. Apply board/date-aware limits and costs, and disallow suspended/anomalous fills.
   The current stamp-tax constant and Shanghai-only transfer-fee branch require
   historical review before being used for 2020-2024 net returns.
4. Then run one fixed five-session reversal baseline with next-session execution,
   no parameter search, and a separately declared liquidity/slippage model.
   Keep 2020-2022 development and 2023-2024 exploratory validation separate.
   The latter overlaps prior V1 development and is not a new independent test.
   The reserved 2025 period remains untouched.

Relevant historical fee references: [2023 stamp-tax change](https://fgk.chinatax.gov.cn/zcfgk/c102416/c5211343/content.html)
and [ChinaClear's 2022 transfer-fee notice, reproduced by Sina](https://finance.sina.com.cn/money/bond/2022-04-28/doc-imcwipii6993883.shtml).
