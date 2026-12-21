"""Read-only history capacity audit. No fitted coefficients, labels, orders or network."""

from __future__ import annotations

import gzip
import hashlib
import json
import sqlite3
import time
from collections import Counter
from contextlib import closing

import numpy as np
import pandas as pd
import pyarrow as pa

from qtrade.backtest.swing_study import verify
from qtrade.data.research_amihud_size import known_size
from qtrade.data.research_cost_basis import listed_history
from qtrade.data.research_size_transfer import equity_rows
from qtrade.data.research_smc_search_inputs import load_prefix
from qtrade.strategies.research_factor_library import features
from qtrade.strategies.research_public_alphas import public_features
from qtrade.strategies.research_w036 import reconstruct
from qtrade.strategies.research_w036_e import design, positions
from scripts.audit_size_transfer import events_by_code, price_checks
from scripts.collect_size_review import histories
from scripts.collect_size_transfer import OUT, PILOT, TERMINATIONS, batches, frames, get, scope
from scripts.run_size_portfolios import PINS, SIZE, inputs, read_batch, share_events
from scripts.run_size_portfolios import batches as original_batches
from scripts.study_core_screen import ATLAS, BASE, CAP, PIN, ROOT, checked, limits, styles, usage
from scripts.study_size_review import PANEL

YEARS = ("2021", "2022", "2023", "2024")


def signal_indices(days: list[str], caps: dict, year: str) -> list[int]:
    """Mirror the annual 23-tick clock without widening the development-only runner."""
    if not days or year not in YEARS or days != sorted(set(days)) or days[-1] > "2024-12-31":
        raise ValueError("Unexpected calendar")
    i = days.index(min(d for d in caps if d[:4] == year))
    if i < 240 or i + 226 >= len(days) or days[i + 226][:4] != year:
        raise ValueError("Incomplete warmup or runoff")
    if any(d not in caps for d in days[i : i + 221 : 10]):
        raise ValueError("Missing scheduled snapshot")
    return list(range(i, i + 220, 20))


def _load() -> tuple:
    source = json.loads(checked(ROOT / "data/research/ashare_swing_v3/protocol.json", PANEL))
    caps = json.loads(gzip.decompress(checked(OUT / "study/snapshots.json.gz", CAP)))
    base, events, endings, days, market = load_prefix(ROOT, source, "review")
    extra, _, _, sessions = scope()
    if days != sessions or days != [r["date"] for r in market] or days[-1] != "2024-12-31":
        raise ValueError("Calendar/index mismatch")
    original = set(base)
    if len(original) != 100 or len(set(extra)) != 100 or original.intersection(extra):
        raise ValueError("Expected two disjoint historical cohorts")
    tape = {d: {} for d in days}

    def add(code: str, frame: pd.DataFrame) -> None:
        for row in frame.to_dict("records"):
            tape[row["session_date"]][code] = row

    for code, frame in base.items():
        add(code, frame)
    del base
    terms = events_by_code(extra)
    for code, frame, _ in frames():
        price_checks(code, frame, terms[code])
        add(code, frame)
    events.extend(e for group in terms.values() for e in group)
    endings.update({c: v[0] for c, v in TERMINATIONS.items()})
    return days, caps, tape, verify(events, days), endings, original, extra


def _shares(extra: list[str], caps: dict) -> dict:
    # Only read the archived change tables, not the prior strategy's order ledgers.
    codes, dates = inputs()
    hashes = json.loads(checked(SIZE / "analysis/audit.json", PINS["size_audit"]))["raw_sha256"]
    records = {}
    for i, names in enumerate(original_batches(codes)):
        key = f"shares/batch_{i:02}"
        raw = read_batch(SIZE / key, names, dates, True)
        if hashlib.sha256(raw).hexdigest() != hashes[key]:
            raise ValueError("Equity archive changed")
        records.update(share_events(raw, names, dates))
    late, _ = histories(collect=False)
    records.update(late)
    needed = set().union(*caps.values())
    records.update(equity_rows(get(OUT / "equity", "pilot"), PILOT))
    for k, names in batches([c for c in extra if c in needed and c not in PILOT], 3):
        records.update(equity_rows(get(OUT / "equity", k), names))
    return records


def _inputs(past: list[str], section: dict, tape: dict, actions: dict, shares: dict) -> tuple:
    # Use the original reference mask and W036 availability, never score stocks.
    x = features(past, section, tape, actions)[BASE]
    x["W036"] = public_features(past, list(x.index), section, tape, actions, shares)["W036"]
    parts = reconstruct(past, x.W036, tape, actions).dropna()
    price, _ = positions(past, parts.index, tape, actions)
    controls = styles(x.loc[parts.index], section, past[-1])
    design(price, controls, parts)
    return x, set(parts.index)


def check_path(window: list[str], code: str, tape: dict, actions: dict, endings: dict) -> bool:
    """Check for structural gaps after selection. Do not exclude halted observations."""
    if len(window) != 22 or window != sorted(set(window)) or window[-1] > "2024-12-31":
        raise ValueError("Unexpected valuation window")
    if code in endings and endings[code] <= window[-1]:
        raise ValueError("Delisting within valuation window")
    halted = False
    last = tape[window[0]][code]["close"]
    for day in window[1:]:
        r = tape[day][code]
        if not (r["open"] > 0 and r["preclose"] > 0 and r["adjustflag"] == "3"):
            raise ValueError("Invalid price or adjustment")
        if (code, day) not in actions and not abs(r["preclose"] - last) <= 0.011:
            raise ValueError("Unexplained reference change")
        halted |= r["vendor_trade_status"] != "1" or bool(r["observed_activity_blocked"])
        last = r["close"]
    return halted


def run() -> None:
    limits()
    start = time.monotonic()
    pa.set_cpu_count(1)
    pa.set_io_thread_count(1)
    with ATLAS.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != PIN:
            raise ValueError("Changed reference atlas")
    days, caps, tape, actions, endings, original, extra = _load()
    names = original.union(extra)
    records = _shares(extra, caps)
    if not set(records) <= names:
        raise ValueError("Unexpected equity issuer")
    shares = {
        c: dict(zip(days, listed_history(days, rows, max(caps)), strict=True))
        for c, rows in records.items()
    }
    warmup = [d for d in days if d[:4] == "2020"]
    coverage = Counter(
        sum(int(np.isfinite(shares[c][d])) for d in warmup) if c in shares else 0 for c in names
    )
    print("2020 days with listed shares per issuer", coverage, "first full window", days[240])
    for c in sorted(names - set(records)):
        rows = [tape[d][c] for d in warmup if c in tape[d]]
        active = sum(
            r["vendor_is_st"] == "0"
            and r["vendor_trade_status"] == "1"
            and not r["observed_activity_blocked"]
            for r in rows
        )
        print("No equity archive", c, "2020 rows/active non-ST", len(rows), active)
    print(
        "sessions, bars, complete, delisted",
        len(days),
        sum(map(len, tape.values())),
        len(names - set(endings)),
        len(endings),
    )
    for year in ("2020", *YEARS):
        ds = [d for d in days if d[:4] == year]
        if any(
            set(tape[d]) != {c for c in names if c not in endings or d <= endings[c]} for d in ds
        ):
            raise ValueError("Unexplained missing or extra dates")
        ticks = [d for d in caps if d[:4] == year]
        for d in ticks:
            for c, cap in caps[d].items():
                if cap != known_size(records[c], d, tape[d][c]["close"]):
                    raise ValueError(f"Historical share discrepancy {d} {c}")
        print(
            year,
            "days/bars/events/snapshots/stock-days",
            len(ds),
            sum(len(tape[d]) for d in ds),
            sum(d[:4] == year for _, d in actions),
            len(ticks),
            sum(len(caps[d]) for d in ticks),
        )

    with closing(sqlite3.connect(ATLAS.as_uri() + "?mode=ro&immutable=1", uri=True)) as db:
        for year in YEARS:
            sizes, seen, old, halted, masked = [], set(), 0, 0, 0
            indices = signal_indices(days, caps, year)
            for i in indices:
                t = days[i]
                x, codes = _inputs(days[i - 240 : i + 1], caps[t], tape, actions, shares)
                if year in ("2021", "2022"):
                    prior = pd.read_sql_query(
                        f"SELECT code,{','.join(BASE)},W036 FROM exposures WHERE day=? ORDER BY code",
                        db,
                        params=(t,),
                        index_col="code",
                    )
                    pd.testing.assert_frame_equal(x, prior, check_names=False, atol=1e-10, rtol=0)
                masked += len(caps[t]) - len(codes)
                seen.update(codes)
                sizes.append(len(codes))
                old += len(codes.intersection(original))
                halted += sum(
                    check_path(days[i : i + 22], c, tape, actions, endings) for c in codes
                )
            print(
                year,
                "first/last/through",
                days[indices[0]],
                days[indices[-1]],
                days[indices[-1] + 21],
                "counts",
                sizes,
                "total/original/extra/unique/masked/halted",
                sum(sizes),
                old,
                sum(sizes) - old,
                len(seen),
                masked,
                halted,
            )
    print(usage(start))


if __name__ == "__main__":
    run()
