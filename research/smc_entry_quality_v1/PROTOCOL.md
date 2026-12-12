# Frozen V2 entry-quality diagnostic

Scope: original 100-stock 2020-2024 data, all 41 archived V2 signals and original
fills. Do not adopt the profit-protection candidate or change any rule. No new
account backtests, parameter search, feature combinations, collection, LLM calls,
2025 prices, UI changes, database writes or production configuration changes.

## Descriptive question, not a new filter

Why did some executed trades fail without developing substantial favorable price
movement? The fixed primary label is a CLOSED net loss with maximum close gain
below +1 initial R on complete held sessions BEFORE THE FIRST SALE. Initial R is
actual entry fill minus the original stop, not a tuned percentage. This follows
the preceding 1R study; it is not a newly discovered or optimized boundary.

All executed cycles remain in the report: closed winners, flat trades, closed
losses reaching +1R, closed losses below +1R, unknown paths, and open/right-censored
cycles. Rejected/unattempted signals remain separate, with NO fictitious trade PNL.
All counts, dates, missing reasons and denominators must be explicit.

## Information-time boundaries

1. Confirmation-close information (available after that close, not before it):
   fixed sweep-to-confirmation age; confirmation close relative to the sweep high
   and old high5; ATR14/close; planned stop distance at confirmation; close/MA60;
   MA60/five-session-prior MA60; prior completed-week close/weekly MA20;
   confirmation volume/prior20 mean volume (denominator excludes confirmation);
   stock close returns over 5 and 20 sessions; confirmation close location within
   its own bar; CSI300 close/MA60 and prior20 close return.
2. Opening observation: next-session open, gap from confirmation close, gap/ATR,
   and stop fraction using that open. Actual fill/R belongs to execution metadata,
   not the preceding close. Do not use entry-day high, low, close, volume, amount
   or end-of-day status to describe pre-entry information.
3. Post-entry outcomes: held close/high excursions, early loss of confirmation
   level, exit reason/date, realized/marked PNL and costs. These never enter the
   confirmation/open features or generate new orders.

Verify EACH archived signal against the original V2 scanner using ONLY price and
event prefixes through its confirmation date. This rechecks existing causality,
not a new strategy experiment. Known exchange-calendar dates may extend beyond
the prefix to identify the next session. No current-week final price is used as
a completed weekly observation. Tests mutate/trap future and entry-day data.

Use only the above fixed fields. Summarize median/min/max and counts by the fixed
outcome groups, without fitting models, choosing cutoffs or simulating filters.
Financial statements, historical industry membership, news, social sentiment and
sector heat are NOT available as certified inputs here; do not relabel price or
volume features as those facts.

## Outcome conservatism

Exclude the FIRST SALE date from favorable close/high statistics, even if it is
only a partial sale. That prevents mixing full-size and reduced-size exposure or
using a high that occurred after exit. For an intraday first sale, separately flag
whether that day's high crosses +1R: before/after sale ordering is UNKNOWN. An
opening exit excludes its whole subsequent bar. Never describe these extrema as
executable profit or as proof that a take-profit order could have filled.

Missing/invalid/halted bars, delisting or corporate-action/coordinate breaks in
the observed path yield UNKNOWN, not zero excursion. Open trades stay censored,
not completed failures. Closed loss/close-below-1R is an outcome-conditioned label,
not evidence one could have known to avoid the trade. Also show high-only reaches
and exit-day ambiguities. Do not omit inconvenient unknowns or rejected signals.

## Interpretation and resources

Reconcile original account cash, positions, fees and NAV, matching the previous
trade-review artifacts exactly. Keep independent development and exploratory
validation accounts separate. Show entry-date and overlapping holding-interval
clusters; overlapping stocks are not independent trials. Reused validation years
and outcome-selected loss groups are not an independent OOS or causal experiment.

Freeze code/input/archive hashes before decoding the new diagnostic. Run synthetic
tests first. One worker and numerical/Arrow thread, <=100 stocks, <=150000 rows,
<=1000 signals, <=120 CPU seconds, <=16 MiB/output file. Block networking, isolate
tests in temporary directories, create new outputs only, and hash protected old
files before/after. Repeating this same diagnostic for reproducibility is allowed.
