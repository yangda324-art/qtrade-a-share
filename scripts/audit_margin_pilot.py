"""Reconcile only the approved historical margin reports, with networking disabled."""

from __future__ import annotations

import json
import time
from collections import Counter
from decimal import Decimal
from hashlib import sha256
from pathlib import Path
from statistics import median

from scripts.probe_margin_history import DATES, OUT, endpoint
from scripts.study_batch_swing import _write_new, limits, load_panel, usage

SIGNALS = ("2021-06-04", "2022-11-14", "2023-06-12", "2024-09-12")


def source(kind: str, day: str, out: Path = OUT) -> tuple[bytes, dict]:
    (f,) = out.glob(f"*-{kind}-{day}.raw")
    raw = f.read_bytes()
    meta = json.loads(f.with_suffix(".result.json").read_bytes())
    url, params, _ = endpoint(kind, day)
    if (
        meta["kind"] != kind
        or meta["day"] != day
        or meta["status"] != 200
        or meta["error"]
        or meta["url"] != url
        or meta["params"] != params
        or meta["bytes"] != len(raw)
        or meta["sha256"] != sha256(raw).hexdigest()
    ):
        raise ValueError("Report provenance mismatch")
    return raw, dict(
        file=f.name,
        sha256=meta["sha256"],
        requested=meta["started"],
        completed_epoch=meta["finished"],
        url=url,
        params=params,
    )


def counts(rows: list[dict]) -> dict:
    states = Counter(r["state"] for r in rows)
    values = [r["delta"] for r in rows if r["state"] == "comparable"]
    both = len(values) + states["blocked"]
    return dict(
        eligible=len(rows),
        both=both,
        only_old=states["old"],
        only_new=states["new"],
        neither=states["absent"],
        blocked=states["blocked"],
        comparable=len(values),
        zero_both=sum(r["old"] == r["new"] == 0 for r in rows if r["state"] == "comparable"),
        unchanged=values.count(0),
        changed=len(values) - values.count(0),
        up=sum(v > 0 for v in values),
        down=sum(v < 0 for v in values),
        distinct=len(set(values)),
        median_abs=median(map(abs, values)) if values else None,
    )


def compare(eligible: dict, x: dict, y: dict, blocked: dict) -> dict:
    rows = []
    for code in sorted(eligible):
        old, new = x.get(code), y.get(code)
        if old is None:
            state = "absent" if new is None else "new"
        elif new is None:
            state = "old"
        else:
            state = "blocked" if code in blocked else "comparable"
        rows.append(
            dict(
                code=code,
                old=old,
                new=new,
                state=state,
                reason=blocked.get(code),
                delta=new - old if state == "comparable" else None,
            )
        )
    venues = {k: counts([r for r in rows if r["code"].startswith(k + ".")]) for k in ("sh", "sz")}
    all_rows = counts(rows)
    passed = (
        all_rows["comparable"] >= 60
        and min(v["comparable"] for v in venues.values()) >= 10
        and all_rows["changed"] >= 20
    )
    return dict(total=all_rows, venues=venues, passed=passed, rows=rows)


def run() -> None:
    limits()
    start = time.monotonic()
    from qtrade.data.research_margin_pilot import shanghai, shenzhen
    from scripts.audit_size_transfer import RIGHTS

    attempts = [json.loads(p.read_bytes()) for p in sorted(OUT.glob("*.result.json"))]
    if (
        len(attempts) > 32
        or sum(r["budget_bytes"] for r in attempts) > 32_000_000
        or len(attempts) != len(list(OUT.glob("*.start.json")))
        or any(r["day"] not in DATES for r in attempts)
    ):
        raise ValueError("Pilot budget or date violation")
    caps, tape, events, _, calendar = load_panel()
    windows = {}
    for i, signal in enumerate(SIGNALS):
        j = calendar.index(signal)
        days = calendar[j - 6 : j]
        a, b = days[0], days[-1]
        if (a, b) != DATES[i * 2 : i * 2 + 2] or len(caps[signal]) != (171, 183, 183, 180)[i]:
            raise ValueError("Changed schedule")
        tables, checks, blocked = {}, {}, {}
        for day in (a, b):
            sr, sp = source("sh", day)
            zr, zp = source("sz", day)
            mr, mp = source("sz_meta", day)
            s, sc = shanghai(day, sr)
            amounts = {}
            z, zc = shenzhen(day, zr, mr, amounts=amounts)
            tables[day] = s | z
            checked = 0
            mismatch = []
            for code in caps[signal].keys() & z.keys():
                price = Decimal(str(tape[day][code]["close"]))
                if abs(price * z[code] - amounts[code]) > 1:
                    blocked[code] = "sz_amount_price_mismatch"
                    mismatch.append(code)
                elif z[code]:
                    checked += 1
            checks[day] = dict(
                sh=sc,
                sz=zc,
                provenance=[sp, zp, mp],
                available=calendar[calendar.index(day) + 1],
                nonzero_price_checks=checked,
                price_mismatch=sorted(mismatch),
            )
        for e in events:
            if a < e["ex_date"] <= b and Decimal(str(e["share_multiplier"])) != 1:
                blocked[e["code"]] = "share_unit_change"
        if a < RIGHTS[1] <= b:
            blocked[RIGHTS[0]] = "paid_rights"
        for c in caps[signal]:
            if any(
                tape[d][c]["vendor_trade_status"] != "1" or tape[d][c]["observed_activity_blocked"]
                for d in days
            ):
                blocked[c] = "halt_or_uncertain"
        result = compare(caps[signal], tables[a], tables[b], blocked)
        result["sources"] = checks
        windows[signal] = result
        print(
            signal,
            result["total"],
            "price checks",
            [(v["nonzero_price_checks"], len(v["price_mismatch"])) for v in checks.values()],
        )
    audit = dict(
        windows=windows,
        passed=all(v["passed"] for v in windows.values()),
        requests=len(attempts),
        bytes=sum(r["bytes"] for r in attempts),
        budget_bytes=sum(r["budget_bytes"] for r in attempts),
        usage=usage(start),
        historical_only=True,
        first_release_verified=False,
    )
    _write_new(OUT / "audit.json", audit)
    print(audit["passed"], audit["usage"])


if __name__ == "__main__":
    run()
