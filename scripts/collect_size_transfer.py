"""Phase 9: fill just the archived, price-blind list of gaps."""

from __future__ import annotations

import argparse
import csv
import gzip
import io
import json
import subprocess
import sys
import time
from hashlib import sha256
from pathlib import Path

from qtrade.data.research_amihud_size import known_size
from qtrade.data.research_baostock import query
from qtrade.data.research_cohort import read_archive
from qtrade.data.research_dividends import read_dividends
from qtrade.data.research_expansion import INPUT_PATHS, validate_expansion
from qtrade.data.research_normalization import normalize_daily, review_listing_end
from qtrade.data.research_size_review import fetch, params
from qtrade.data.research_size_transfer import dividend_params, dividends, equity_rows
from qtrade.data.research_smc_probe import sessions
from scripts.run_size_portfolios import ROOT, _write_new, checked

BASE = ROOT / "research/smc_expansion_v1"
PLAN = ROOT / "research/size_transfer_v1"
OUT = ROOT / "data/research/size_transfer_v1"
LOCK = "612df9d9dfc83177b8e55ce0ee5d42d36d5f5bed8b6e4fd56ca5f8c678179dcc"
PLAN_HASH = "bbc96df73a1c456e93c09cff70d0b9420c3480f1fb85757b0b7424332b5cb4d9"
PILOT = ["sz.002271", "sz.002196", "sh.688028"]
TERMINATIONS = {
    "sz.002220": ("2020-08-11", "2020-08-10"),
    "sz.000976": ("2024-08-27", "2024-07-25"),
    "sh.600891": ("2021-05-12", "2021-04-30"),
}


def scope() -> tuple:
    lock = json.loads(checked(BASE / "cohort.json", LOCK))
    validate_expansion(ROOT, lock)
    checked(PLAN / "PLAN.md", PLAN_HASH)
    raw = checked(
        PLAN / "coverage.csv", "e8d6c7018fc54b7063fbbc5e79e866715a49005726a524f3f1ede5860aaace12"
    )
    rows = list(csv.DictReader(io.StringIO(raw.decode())))
    codes = [r["code"] for r in rows]
    missing = [r["code"] for r in rows if r["raw_status"] == "missing"]
    if codes != lock["collection_order"] or len(missing) != 45 or missing[:3] != PILOT:
        raise ValueError("Frozen membership changed")
    days = sessions(json.loads((ROOT / INPUT_PATHS["calendar"]).read_bytes()))
    if len(days) != 1212 or days[-1] != "2024-12-31":
        raise ValueError("Calendar drift")
    return codes, missing, lock["data_protocol"], days


def store(folder: Path, key: str, raw: bytes, **info) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    blob = gzip.compress(raw, mtime=0)
    with (folder / f"{key}.json.gz").open("xb") as f:
        f.write(blob)
    _write_new(
        folder / f"{key}.json", dict(sha256=sha256(blob).hexdigest(), plan=PLAN_HASH, **info)
    )


def get(folder: Path, key: str) -> bytes:
    meta = json.loads((folder / f"{key}.json").read_bytes())
    if meta["plan"] != PLAN_HASH:
        raise ValueError("Unexpected archive")
    return gzip.decompress(checked(folder / f"{key}.json.gz", meta["sha256"]))


def old_bars() -> dict:
    saved = {}
    for batch in range(1, 4):
        folder = BASE / f"batch_{batch:02}"
        manifest = json.loads((folder / "manifest.json").read_bytes())
        if manifest["lock_sha256"] != LOCK:
            raise ValueError("Extension lock mismatch")
        for r in manifest["records"]:
            for a in r["attempts"]:
                if "file" in a:
                    saved[r["code"]] = (folder / a["file"], a["sha256"])
    return saved


def prices(sdk: Path, batch: int) -> None:
    _, missing, plan, days = scope()
    folder = OUT / "prices"
    if batch:
        checked_pilot()
    start = time.monotonic()
    failures = 0
    for code in [PILOT, missing[3:15], missing[15:30], missing[30:]][batch]:
        if (folder / f"{code}.json").exists():
            get(folder, code)
            continue
        for attempt in range(1, 3):
            error = folder / f"{code}.error{attempt}.json"
            if error.exists():
                continue
            if failures >= 3 or time.monotonic() - start > 265:
                raise TimeoutError("Stopped at fixed batch budget")
            try:
                raw = query(sdk, kind="daily", start=plan["start"], end=plan["end"], code=code)
                _, s = normalize_daily(json.loads(raw), code=code, plan=plan, sessions=set(days))
                if s["quality_issues"]:
                    raise ValueError("Quality issue")
            except (OSError, ValueError) as exc:
                folder.mkdir(exist_ok=True, parents=True)
                _write_new(error, dict(error=str(exc)[:550], code=code, attempt=attempt))
                print(code, attempt, str(exc)[:130], flush=True)
                time.sleep(0.5)
                continue
            store(folder, code, raw, attempt=attempt, rows=s["rows"])
            print(code, s["rows"], round(time.monotonic() - start, 1), flush=True)
            failures = 0
            break
        else:
            failures += 1
        time.sleep(0.3)


def checked_pilot() -> None:
    marker = json.loads((OUT / "pilot.json").read_bytes())
    if marker["plan"] != PLAN_HASH or marker["codes"] != PILOT or not marker["accepted"]:
        raise ValueError("Pilot not cleared")


def pilot() -> None:
    _, _, plan, days = scope()
    for code in PILOT:
        _, s = normalize_daily(
            json.loads(get(OUT / "prices", code)), code=code, plan=plan, sessions=set(days)
        )
        if s["missing_sessions"] or s["quality_issues"] or s["rows"] != 1212:
            raise ValueError("Pilot history mismatch")
    for category, call, config in [
        ("equity", fetch, params),
        ("actions", dividends, dividend_params),
    ]:
        if not (OUT / category / "pilot.json").exists():
            store(OUT / category, "pilot", call(PILOT), params=config(PILOT), codes=PILOT)
    eq = equity_rows(get(OUT / "equity", "pilot"), PILOT)
    for c, d, n, q in [
        (PILOT[0], "2024-07-02", 2499639552, 1995547246),
        (PILOT[0], "2024-07-03", 2436315528, 1932223222),
        (PILOT[1], "2024-06-05", 497669930, 482543018),
        (PILOT[1], "2024-06-06", 497669930, 492185018),
        (PILOT[2], "2024-10-10", 153413344, 144608220),
        (PILOT[2], "2024-10-11", 151997828, 143192704),
    ]:
        x = known_size(eq[c], d, 1)
        if (x.get("shares"), x.get("listed")) != (n, q):
            raise ValueError(f"Failed pilot: {c} {d}: {x}")
    acts = json.loads(get(OUT / "actions", "pilot"))["result"]
    if acts["count"] != len(acts["data"]) or acts["count"] != 15:
        raise ValueError("Missing pilot action history")
    for c, n in zip(PILOT, (7, 0, 8), strict=True):
        rows = json.loads(get(OUT / "prices", c))["rows"]
        changes = [
            r[0]
            for p, r in zip(rows[:-1], rows[1:], strict=True)
            if abs(float(p[5]) - float(r[6])) > 0.005
        ]
        ex = sorted(r["EX_DIVIDEND_DATE"][:10] for r in acts["data"] if r["SECURITY_CODE"] == c[3:])
        paid = sorted(r["dividOperateDate"] for r in read_dividends(get(OUT / "payments", c), c))
        if not (len(ex) == n and changes == ex == paid):
            raise ValueError(f"Pilot ex-date mismatch: {c}")
    print("price, share and notice checks passed", sum(map(len, eq.values())), acts["count"])
    if not (OUT / "pilot.json").exists():
        _write_new(OUT / "pilot.json", dict(plan=PLAN_HASH, codes=PILOT, accepted=True, anchors=6))


def frames():
    codes, missing, plan, days = scope()
    saved = old_bars()
    if set(saved) != set(codes) - set(missing):
        raise ValueError("Previous price coverage changed")
    for c in codes:
        payload = read_archive(*saved[c]) if c in saved else json.loads(get(OUT / "prices", c))
        frame, s = normalize_daily(payload, code=c, plan=plan, sessions=set(days))
        end = None
        if c in TERMINATIONS:
            d, last = TERMINATIONS[c]
            end = dict(code=c, delisting_date=d, notice_last_trading_date=last)
        review = review_listing_end(frame, s, end)
        if s["quality_issues"] or review["conflicts"] or review["unexplained_missing_sessions"]:
            raise ValueError(
                f"Pending price review: {c} {review['conflicts']} {s['missing_sessions'][:3]}"
            )
        yield c, frame, s


def periods(calendar: list[str]) -> dict:
    from qtrade.backtest.size_portfolios import signal_days
    from qtrade.backtest.swing_runoff import reserve_exit

    parts = {}
    for key, start, end, n, m in [
        ("dev", "2021-01-04", "2023-12-29", 727, 72),
        ("review", "2024-01-02", "2024-12-31", 242, 23),
    ]:
        days = [d for d in calendar if start <= d <= end]
        signals, last = signal_days(days)
        plan = reserve_exit(days, {d: ["placeholder"] for d in signals} | {last: []})
        if len(days) != n or len(plan) != m + 1:
            raise ValueError("Changed period")
        parts[key] = (days, sorted(plan))
    return parts


def requirements() -> dict:
    from qtrade.strategies.research_swing import HISTORY

    days = scope()[3]
    signals = [days.index(d) for _, dates in periods(days).values() for d in dates[:-1]]
    needs = {}
    for c, f, s in frames():
        blocked = set(s["suspended_sessions"] + s["unknown_activity_sessions"])
        st = set(s["st_sessions"])
        present = set(f.session_date)
        needs[c] = [
            days[i]
            for i in signals
            if days[i] not in st
            and present.issuperset(days[i - HISTORY : i + 1])
            and blocked.isdisjoint(days[i - HISTORY + 1 : i + 1])
        ]
    return needs


def collect(folder: Path, key: str, codes: list[str], call, validate, **info) -> None:
    if (folder / f"{key}.json").exists():
        validate(get(folder, key), codes)
        return
    folder.mkdir(exist_ok=True, parents=True)
    for attempt in (1, 2):
        error = folder / f"{key}.error{attempt}.json"
        if error.exists():
            continue
        try:
            raw = call(codes)
            validate(raw, codes)
        except (OSError, ValueError, subprocess.TimeoutExpired) as exc:
            _write_new(error, dict(codes=codes, error=str(exc)[:400]))
            time.sleep(1)
            continue
        store(folder, key, raw, attempt=attempt, codes=codes, **info)
        print(folder.name, key, len(codes), flush=True)
        time.sleep(0.3)
        return
    raise ValueError(f"Unresolved batch: {folder.name} {key}")


def payment(sdk: Path, code: str) -> None:
    def call(codes):
        p = subprocess.run(
            [sys.executable, "-B", "-m", "qtrade.data.research_dividends", str(sdk), codes[0]],
            timeout=35,
            capture_output=True,
        )
        if p.returncode:
            raise ValueError(p.stderr.decode()[-300:])
        return p.stdout

    collect(OUT / "payments", code, [code], call, lambda raw, cs: read_dividends(raw, cs[0]))


def batches(codes: list[str], size: int):
    for i in range(0, len(codes), size):
        yield f"batch_{i // size:02}", codes[i : i + size]


def supplement(sdk: Path) -> None:
    from qtrade.data.research_size_transfer import action_rows

    pilot()
    needs = requirements()
    names = [c for c in needs if needs[c] and c not in PILOT]
    print(
        "eligible",
        len(names) + 3,
        "no qualifying day",
        [c for c in needs if not needs[c]],
        flush=True,
    )
    for key, cs in batches(names, 3):
        collect(OUT / "equity", key, cs, fetch, equity_rows, params=params(cs))
    more = [c for c in list(needs)[20:] if c not in PILOT]
    for key, cs in batches(more, 5):
        collect(OUT / "actions", key, cs, dividends, action_rows, params=dividend_params(cs))
    for _, cs in batches([c for c in more if c != "sh.603927"], 15):
        start = time.monotonic()
        for c in cs:
            if time.monotonic() - start > 1165:
                raise TimeoutError("Payment batch time budget")
            payment(sdk, c)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sdk", type=Path, required=True)
    parser.add_argument("--batch", type=int, choices=range(5), required=True)
    args = parser.parse_args()
    if args.batch == 4:
        supplement(args.sdk)
    else:
        prices(args.sdk, args.batch)
        if not args.batch:
            for code in PILOT:
                payment(args.sdk, code)
            pilot()
