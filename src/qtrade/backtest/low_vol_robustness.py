"""Frozen volatility signal: matched-exposure attribution and disjoint cohort checks."""

from __future__ import annotations

from collections import Counter, defaultdict
from hashlib import sha256
from math import isclose, isfinite

import numpy as np

from qtrade.backtest.swing_study import START
from qtrade.backtest.turnover_alpha import _labels, evaluate_scores
from qtrade.strategies.research_volatility import cross_section, remove_controls

ARM = "unique_total"
CONTROLS = tuple(f"control_{i:02}" for i in range(8))


def signal_schedule(
    eligible: dict,
    tape: dict,
    terms: dict,
    actions: dict,
    endings: dict,
    calendar: list[str],
    market: dict,
    reference: dict,
    *,
    full: bool,
) -> tuple[dict, dict]:
    """Rebuild ranks inside the pool, before using labels. Preserve the original dates."""
    fixed, periods = {}, {}
    dates = sorted(reference)
    if len(dates) != 24 or reference[dates[-1]]:
        raise ValueError("Missing frozen selection or liquidation date")
    for d, next_d in zip(dates[:-1], dates[1:], strict=True):
        i = calendar.index(d)
        horizon = calendar[i : i + 12]
        if i < 240 or len(horizon) != 12 or horizon[-2] != next_d or horizon[-1][:4] != d[:4]:
            raise ValueError("Changed holding interval")
        scores, ranks = cross_section(calendar[i - 60 : i + 1], tape, market, actions, eligible[d])
        fixed[d] = scores[ARM].nlargest(20, keep="first").index.tolist()
        if full and fixed[d] != reference[d]:
            raise ValueError("Full-pool selection drift")
        future, flags, _ = _labels(scores.index.tolist(), horizon, tape, terms, endings)
        y = remove_controls(future.loc[ranks.index].rank(), ranks.drop(columns="total"))
        metrics = evaluate_scores(scores[ARM], future)
        if metrics["target"] != fixed[d]:
            raise ValueError("Label-dependent target")
        periods[d] = dict(
            partial=float(scores[ARM].corr(y)),
            lift=metrics["lift"],
            eligible=len(ranks),
            flags=flags,
        )
    fixed[dates[-1]] = []
    return fixed, periods


def random_schedule(pool: str, key: str, eligible: dict, fixed: dict) -> dict:
    """Use target retention, not the subsequent number of actual fills."""
    result = {}
    prior, previous_target = set(), set()
    for d in sorted(fixed):
        target = set(fixed[d])
        if not target:
            result[d] = []
            continue
        if len(target) != 20 or not target.issubset(eligible[d]):
            raise ValueError("Invalid factor basket")
        keep = len(target & previous_target)
        ordered = sorted(
            eligible[d],
            key=lambda c: sha256(f"20261217:{pool}:{key}:{d}:{c}".encode()).digest(),
        )
        retained = [c for c in ordered if c in prior][:keep]
        added = [c for c in ordered if c not in prior][: 20 - len(retained)]
        if len(retained) + len(added) != 20:
            raise ValueError("Insufficient control universe")
        result[d] = retained + added
        prior, previous_target = set(result[d]), target
    return result


def _advance(
    values: dict,
    tape: dict,
    day: str,
    endings: dict,
    *,
    overnight: bool,
    previous: str,
    actions: dict,
) -> float:
    """Mark a drifting stock basket. Cash entitlement adds return, not share weight."""
    if not values:
        return 0.0
    start = sum(values.values())
    cash = 0.0
    for c, value in values.items():
        row = tape[day][c]
        if c in endings and endings[c] <= day:
            raise ValueError("Unknown benchmark recovery")
        if overnight:
            base, finish = tape[previous][c]["close"], row["open"]
            e = actions.get((c, day))
            if e:
                if e["record_date"] != previous or e["announcement_date"] > previous:
                    raise ValueError("Unverified benchmark entitlement")
                cash += value / base * float(e["cash_per_share_before_tax"])
                finish *= float(e["share_multiplier"])
            elif not abs(row["preclose"] - base) <= 0.011:
                raise ValueError("Unresolved benchmark price change")
        else:
            base, finish = row["open"], row["close"]
        if not (base > 0 and finish > 0 and isfinite(base) and isfinite(finish)):
            raise ValueError("Invalid historical mark")
        values[c] = value * finish / base
    return (sum(values.values()) + cash) / start - 1


def matched_path(
    ledger: dict,
    eligible: dict,
    tape: dict,
    actions: dict,
    endings: dict,
) -> list[dict]:
    """A frictionless attribution index, not an order simulation or a tradable clone."""
    events = defaultdict(list)
    for entry in ledger["journal"]:
        events[entry["date"]].append(entry)
    prior = ""
    shares = Counter()
    basket = {}
    nav = balance = float(START)
    close_weight = 0.0
    path = []
    for m in ledger["marks"]:
        day = m["date"]
        overnight = _advance(
            basket, tape, day, endings, overnight=True, previous=prior, actions=actions
        )
        if close_weight and not basket:
            raise ValueError("Missing overnight benchmark")
        # Balance is cash + receivables - reserve. Payment just moves between accounts.
        for event in events[day]:
            c = event["code"]
            if event["kind"] == "ex_entitlement":
                shares[c] += event["whole_shares"]
                balance += float(event["cash_receivable"]) - float(event["tax_reserve"])
            elif event["kind"] == "fill":
                side = 1 if event["side"] == "buy" else -1
                shares[c] += side * event["quantity"]
                balance -= side * float(event["notional"]) + float(event["fee"])
            elif event["kind"] not in ("record_entitlement", "dividend_paid"):
                raise ValueError("Unexpected ledger event")
        if any(q < 0 for q in shares.values()) or balance < -0.001:
            raise ValueError("Invalid unlevered account")
        opened = sum(q * tape[day][c]["open"] for c, q in shares.items() if q)
        open_weight = opened / (balance + opened)
        if ledger["schedule"].get(prior):
            basket = dict.fromkeys(eligible[prior], 1.0)
        if open_weight and not basket:
            raise ValueError("Missing intraday benchmark")
        if not open_weight and prior >= max(ledger["schedule"]):
            basket = {}
        intraday = _advance(
            basket, tape, day, endings, overnight=False, previous=prior, actions=actions
        )
        daily = (1 + close_weight * overnight) * (1 + open_weight * intraday) - 1
        closed = sum(q * tape[day][c]["close"] for c, q in shares.items() if q)
        if not isclose(closed, m["market_value"], abs_tol=1e-5, rel_tol=0) or not isclose(
            balance + closed, m["net_assets"], abs_tol=1e-5, rel_tol=0
        ):
            raise ValueError("Unreconciled matched portfolio")
        path.append(
            dict(
                date=day,
                overnight_weight=close_weight,
                intraday_weight=open_weight,
                pool_overnight=overnight,
                pool_intraday=intraday,
                benchmark=daily,
                strategy=m["net_assets"] / nav - 1,
            )
        )
        nav = m["net_assets"]
        close_weight = closed / nav
        prior = day
    if not path or close_weight:
        raise ValueError("Unsettled exposure")
    return path


def benchmark_stats(path: list[dict], strategy: dict, controls: dict) -> dict:
    nav = np.cumprod([1.0, *(1 + p["benchmark"] for p in path)])
    returns = np.diff(nav) / nav[:-1]
    net = float(np.prod([1 + p["strategy"] for p in path]) - 1)
    if not isclose(net, strategy["return"], abs_tol=1e-10):
        raise ValueError("Changed net performance")
    average = float(np.mean([p["overnight_weight"] for p in path]))
    if not isclose(average, strategy["exposure"], abs_tol=1e-10):
        raise ValueError("Unmatched prior-close exposure")
    benchmark = float(nav[-1] - 1)
    sd = float(returns.std(ddof=1))
    return dict(
        net=net,
        benchmark=benchmark,
        excess=net - benchmark,
        overnight=average,
        intraday=float(np.mean([p["intraday_weight"] for p in path])),
        drawdown=float(np.max(1 - nav / np.maximum.accumulate(nav))),
        sharpe=float(np.sqrt(252) * returns.mean() / sd) if sd else None,
        controls=control_stats(controls, net),
        passed=net > max(0, benchmark),
    )


def control_stats(controls: dict, net: float) -> dict:
    failed = {k: a["invalid"] for k, a in controls.items() if "invalid" in a}
    if failed:
        return dict(invalid=failed)
    values = [a["return"] for a in controls.values()]
    return dict(
        mean=float(np.mean(values)),
        low=min(values),
        high=max(values),
        beat=sum(net > v for v in values),
        exposure=float(np.mean([a["exposure"] for a in controls.values()])),
        turnover=float(np.mean([a["turnover"] for a in controls.values()])),
    )


def paired_blocks(paths: dict) -> dict:
    """Sample complete dates in 10-session circular blocks inside each year."""
    rng = np.random.default_rng(20261217)
    total = np.zeros(5000)
    observed = 0.0
    for year in ("2023", "2024"):
        diff = np.array([p["strategy"] - p["benchmark"] for p in paths[year]])
        if len(diff) != 242 or not np.isfinite(diff).all():
            raise ValueError("Incomplete annual paired returns")
        # Pre-sum blocks to keep the draws small on a laptop.
        circ = np.concatenate([diff, diff[:9]])
        blocks = np.convolve(circ, np.ones(10), mode="valid")
        starts = rng.integers(0, 242, size=(5000, 25))
        yearly = blocks[starts[:, :24]].sum(axis=1) + circ[starts[:, 24]] + circ[starts[:, 24] + 1]
        total += yearly * (126 / 242)
        observed += float(diff.mean()) * 126
    low, high = np.quantile(total, [0.025, 0.975]).tolist()
    return dict(annual_mean=observed, ci95=[low, high], supported=low > 0)
