# Historical accounting and first fixed-cohort backtest

The 19 previously blocking data-review items are resolved without changing any
raw bar or archive. A new isolated historical account now supports corporate
actions and unresolved delisting claims. The fixed strategy actually ran on all
100 selected securities, separately for 2020-2022 and 2023-2024. Both periods
lost money. This is an execution/accounting baseline, not a successful alpha.

`EVENT_AUDIT.md` and `event_audit_2026-11-06/` remain unchanged as the earlier,
blocked result. The final result is in `accounting_run_v2/`; the first run in
`accounting_run_v1/` is also retained. A minimum-sale-fee cash guard was added
between them. Both runs' accounts, journals and performance match exactly.

## Resolution of the 19 items

Four BaoStock duplicate-date groups now have an explicit canonicalization rule:
merge complementary empty fields only, never sum dividends, and reject any
conflicting nonempty structured field. Display-description alternatives are
preserved in the resolution audit and are not used as financial inputs.

| Security | Ex-date | Resolution |
| --- | --- | --- |
| sh.601688 | 2024-10-25 | Complementary announcement/tax fields; both prose descriptions retained |
| sz.000651 | 2020-11-12 | Complementary before/after-tax cash fields |
| sz.000672 | 2021-05-31 | Complementary after-tax field |
| sz.002772 | 2021-05-20 | Complementary before-tax cash field |

The other 15 items are differential ex-reference calculations, not repairs to
observed prices. Issuer evidence and exact stated or derived terms are in
`action_resolution_v1.json`. The prior Gree 2021 resolution remains in
`action_review_v1.json`, making 16 reviewed reference exceptions in total.

| Security | Newly resolved ex-dates |
| --- | --- |
| sh.603773 | 2021-07-23 |
| sh.603871 | 2023-06-21; 2024-06-18 |
| sh.688037 | 2024-07-17 |
| sz.000651 | 2020-11-12; 2022-04-08; 2022-08-05; 2024-08-28 |
| sz.000672 | 2022-05-30 |
| sz.001979 | 2020-07-23 |
| sz.002194 | 2020-06-01 |
| sz.002407 | 2023-04-25 |
| sz.002756 | 2024-05-30 |
| sz.300109 | 2022-05-30 |
| sz.300417 | 2020-06-04 |

For example, Duofuduo distributed actual cash of 0.6 and capitalization of 0.4
per eligible share, but the reference formula uses 0.597606 and 0.398404 because
repurchased shares do not participate. The account receives actual entitlements,
not those diluted reference terms.
[Issuer notice 2023-036, sections II and IX](https://disc.static.szse.cn/disc/disk03/finalpage/2023-04-19/e0afd299-4ebd-416c-a957-dc3a13b85b29.PDF).

For several exceptions the reference is explicitly derived from issuer-reported
eligible/total share counts, not fitted to observed prices. Some evidence is in
later annual reports: it is retrospective reconciliation, never a predictive
feature. All 331 events now pass archived cross-provider cash/share/timing
checks. This is not independent issuer verification of all 331 events or
certification of complete point-in-time data. Source URLs are recorded but the
new primary documents are not archived with file hashes.

The anomalous sz.002336 suspension row remains intact and non-executable. All
seven delisted securities remain in the original cohort, not removed using
future information.

## Accounting and execution

- Record-date close locks the held quantity. Ex-date creates cash receivables
  and bonus/capitalization shares; repeating a session cannot duplicate credit.
- Cash arrives at the end of the supplied payment date, available the next
  session. Selling the stock does not cancel an already earned dividend.
- Bonus/capitalization shares are valued from the ex-date but cannot be sold
  before their supplied listing date. Ordinary purchases remain T+1 locked.
- Whole shares are allocated conservatively; fractional registrar allocation
  stays an unknown claim, not invented cash or fractional executable shares.
- Delisted/missing held assets retain quantity with unknown value. There is no
  synthetic last-close sale or zero-price write-off. Any unknown account date
  blocks new risk and suppresses aggregate performance, rather than dropping
  that date or forward-filling through it.
- Halted holdings use only an explicitly labelled indicative close mark. They
  are not executable. The two runs contain 33 and 1 such marked account days.
- Price limits are board/date aware, including the ChiNext transition on
  2020-08-24. Unverified exceptional price regimes fail closed. STAR buys are
  deliberately restricted to legal 100-share increments with a 200 minimum.
- Fees use dated stamp and transfer schedules; commission is an assumption of
  3bp with CNY5 minimum. Opening-price slippage is 5bp per side; quantity is
  capped at 1% of prior-session volume. Same-day volume/high/low/close do not
  determine the opening fill price or quantity.

Historical rule references: [SZSE 2020 transition](https://www.szse.cn/aboutus/trends/news/t20200821_580924.html),
[SSE STAR quantities](https://edu.sse.com.cn/tib/ysptj/c/4768085.shtml),
[2023 stamp-duty change](https://fgk.chinatax.gov.cn/zcfgk/c102416/c5211343/content.html).

**Tax limitation:** the account reserves 20% of gross cash dividends and
bonus-share nominal amounts permanently, with no holding-period rebate. This
is a conservative stress assumption, not exact personal FIFO dividend-tax
settlement. Capitalization is assumed from exempt share premium; that premise
has not been verified event by event. The metrics below include this reserve.
The reserve total is CNY223.90 and CNY93.00 respectively. Do not describe these
accounts as a broker-accurate personal after-tax statement.

## Frozen experiment and results

Protocol: `accounting_backtest_protocol_v1.json`, saved before the run. One
parameter set, no fitting: five-session reversal, five lowest-return stocks,
18% target per name, rebalance every five market sessions, next-open reference
execution. Each period starts with CNY100,000. No leverage or terminal forced
liquidation. Target exposure is not guaranteed when sales are blocked or prices
move. Signals use past effective actual distribution entitlements, not a
future-adjusted qfq series.

| Metric | Development 2020-2022 | Exploratory validation 2023-2024 |
| --- | ---: | ---: |
| Sessions | 728 | 484 |
| Final marked net assets, CNY | 47,488.25 | 69,018.90 |
| Total return | -52.51% | -30.98% |
| Annualized return | -22.72% | -17.56% |
| Maximum drawdown | -58.49% | -62.69% |
| Annualized volatility | 26.68% | 31.33% |
| Sharpe (2% risk-free) | -0.906 | -0.522 |
| Sortino | -1.176 | -0.719 |
| Completed position cycles | 611 | 422 |
| Cycle win rate | 41.08% | 43.60% |
| Fill count | 1,268 | 874 |
| Gross turnover / average assets | 207.00x | 144.33x |
| Average / maximum exposure | 77.78% / 99.95% | 81.09% / 99.02% |
| Execution fees, CNY | 13,784.44 | 8,125.10 |

The run exercised 12 held corporate actions, 11 cash payments and 3 share
capitalizations (one was shares-only). There was no unresolved fractional or
post-delisting held claim in these strategy paths. Synthetic tests, rather than
this realized path, exercise bonus-share tax, delayed payment/listing and
post-delisting holdings. One planned validation buy was rejected on the
security's delisting date. This does not establish any of the seven terminal
recovery values; those remain unknown.

2023-2024 overlaps earlier V1 development, so it is **not new independent
out-of-sample evidence**. The reserved 2025 test was not opened. Daily opens
with modeled slippage lack order-book/queue evidence. Full-day vendor activity
is only a retrospective conservative execution veto, not a certified intraday
feed. These negative results do not justify live deployment or establish that
all variants of reversal fail. No parameters were changed after seeing them.

## Resources and reproduction

The final run took **3.634 seconds**, one worker, **254.89 MiB peak RSS**.
The initial run took 4.099 seconds and 258.20 MiB; results were identical.
Numerical/Arrow threads are limited to one, CPU time to 120 seconds, output
files to 32 MiB each. Each run's six output files total about **2.4 MiB**. No additional
dependencies, tick history, parameter grid, DeepSeek calls or live orders.

From the project root, use a new output directory:

```sh
.venv/bin/python scripts/run_cohort_accounting.py \
  --output /tmp/qtrade-cohort-accounting-new
```

The runner validates archived fingerprints and creates only new result files.
Existing application imports can initialize a logger, so the runner and test
commands isolate config/data/cache/database/log paths in a temporary directory
before importing execution code. It does not connect to a broker or market-data
provider. The existing UI and ordinary BacktestEngine are unchanged; use this
research entry point for this dataset.

## Files and checks

New code: `data/research_resolution.py`, `data/research_dataset.py`,
`execution/historical_account.py`, `risk/research_rules.py`,
`strategies/research_reversal.py`, `backtest/cohort_accounting.py` under
`src/qtrade/`; `scripts/run_cohort_accounting.py`; `tests/test_cohort_accounting.py`.
New study files: action-resolution and experiment-protocol JSON, this report,
and `accounting_run_v1/` plus `accounting_run_v2/`, each containing
`{summary,event_audit,resolved_events,protocol,development,exploratory_validation}.json`.

Focused tests cover duplicate conflicts, real cohort resolution, timing and
idempotency, cash/T+1 locks, whole/fractional shares, missing/delisted value,
dated fees/limits, prefix invariance and independent daily journal roll-forward.
Final full pytest: **583 passed in 32.07 seconds**. `ruff check .`, compileall
for source/tests/scripts, and `git diff --check` passed. All **1,673** pre-existing
protected research/data/cache/config/log files retained their SHA-256 hashes;
the final result's source-code fingerprints match the delivered implementation.
Format/mypy were not run because they are non-gating in AGENTS.md. Live UI/market
tests were not run because neither live execution nor UI behavior changed.

Next research work should explain the negative baseline and high turnover
under this same frozen protocol before any new parameter trial. Exact personal
tax settlement and terminal-recovery evidence are separate remaining tasks.
