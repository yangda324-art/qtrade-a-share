"""Pilot-gated collection of the fixed signal dates, with immutable raw batches."""

from __future__ import annotations

import argparse
import gzip
import json
import time
from collections import Counter
from datetime import UTC, datetime
from hashlib import sha256
from pathlib import Path

from qtrade.data.research_amihud_size import (
    EQUITY_URL,
    URL,
    equity_query,
    fetch,
    known_size,
    parse,
    query,
    share_events,
    validate,
)
from qtrade.data.research_swing_prefix import stock_prefix
from scripts.study_amihud_sources import PRICES, ROOT, _write_new, checked, usage

PILOT = ["sh.603871", "sz.300550", "sh.688196"]
ASOF = "b0e33fa1dc68faaddc19ac54a9bfe945c10e4b72d0dc4bbeae5c6607a4932aaa"
PRIOR = ROOT / "data/research/amihud_sources_v1"
PLAN = ROOT / "research/amihud_size_v1/PLAN.md"
PIN = "a9cd0da94af8aca698df73f46566c3fa65746a79f84e244e083ee1bccbe0a703"
HASHES = {
    "protocol": "7edf6490a5de67e1e9c13fd1c1c9cb99ae9857a0df78b6a8531b4853d6fbb635",
    "train": "2460bdbd6c3ecb61fbe0184726d4cbc5d1981335c91290e517aba433ae5a1b2d",
    "validation": "1e6da05663f340fd03acffd820bcc15f16b5deefe7e448b8151c0df0c4547b75",
}


def prior(key: str) -> dict:
    return json.loads(checked(PRIOR / f"{key}.json", HASHES[key]))


def inputs() -> tuple[dict, list[str]]:
    checked(PLAN, PIN)
    hashes = prior("protocol")["prefix_sha256"]
    dates = [p["date"] for stage in ("train", "validation") for p in prior(stage)["periods"]]
    if len(hashes) != 100 or len(dates) != 72:
        raise ValueError("Unexpected scope")
    query(PILOT, dates)
    return hashes, dates


def history(c: str, digest: str) -> list[dict]:
    rows = stock_prefix(sorted(PRICES.glob(c + ".*.json.gz"))[0], c)
    if sha256(json.dumps(rows, allow_nan=False).encode()).hexdigest() != digest:
        raise ValueError("Changed price history: " + c)
    return rows


def classify(row: dict | None, bar: dict | None) -> dict:
    if bar is None:
        return {"status": "no_local_bar", "source_present": row is not None}
    if bar["observed_activity_blocked"]:
        return {"status": "inactive", "source_present": row is not None}
    if row is None:
        return {"status": "source_missing"}
    try:
        fields = validate(row, bar["close"])
    except ValueError as exc:
        return {"status": "unverified", "reason": str(exc)}
    return {"status": "ok", **{k: str(v) for k, v in fields.items()}}


def snapshot(codes: list[str], dates: list[str], hashes: dict, raw: bytes) -> dict:
    source = parse(raw, codes, dates)
    table = {}
    for c in codes:
        prices = {b["session_date"]: b for b in history(c, hashes[c])}
        table[c] = {d: classify(source.get((c, d)), prices.get(d)) for d in dates}
    return table


def equity_snapshot(codes: list[str], dates: list[str], hashes: dict, raw: bytes) -> dict:
    events = share_events(raw, codes, dates)
    out = {}
    for c in codes:
        bars = {r["session_date"]: r for r in history(c, hashes[c])}
        out[c] = {
            d: known_size(events[c], d, bars[d]["close"])
            if d in bars and not bars[d]["observed_activity_blocked"]
            else classify(None, bars.get(d))
            for d in dates
        }
    return out


def check_pilot(table: dict, equity: bool = False) -> None:
    if any(
        len(table[c]) != 72 or any(r["status"] != "ok" for r in table[c].values()) for c in PILOT
    ):
        raise ValueError("Incomplete pilot")
    anchors = [
        ("sh.603871", "2021-06-04", "shares", 219525070),
        ("sh.603871", "2021-06-21", "shares", 285382591),
        ("sz.300550", "2021-01-04", "shares", 189929258),
        ("sz.300550", "2021-10-20", "shares", 264995441),
        ("sh.688196", "2023-05-08", "listed", 30000000),
        ("sh.688196", "2023-05-22", "listed", 120000000),
    ]
    if equity:
        # A change in issued shares can be announced after the effective date.
        anchors = anchors[1:]
        late = table["sh.603871"]["2022-07-15"]
        if late["notice"] >= "2022-07-15" or late["shares"] == 484911995:
            raise ValueError("Late announcement in sample")
    for c, d, k, n in anchors:
        if int(table[c][d][k]) != n:
            raise ValueError(f"Pilot failed at {c} {d} {k}")


def batches(hashes: dict) -> list[list[str]]:
    rest = sorted(set(hashes) - set(PILOT))
    return [PILOT] + [rest[i : i + 5] for i in range(0, len(rest), 5)]


def metadata(codes: list[str], dates: list[str], equity: bool) -> dict:
    if equity:
        checked(PLAN.with_name("ASOF.md"), ASOF)
        return {"url": EQUITY_URL, "params": equity_query(codes, dates), "plan": ASOF}
    return {"url": URL, "params": query(codes, dates), "plan": PIN}


def read_batch(folder: Path, codes: list[str], dates: list[str], equity: bool = False) -> bytes:
    meta = json.loads((folder / "source.json").read_text())
    if not metadata(codes, dates, equity).items() <= meta.items():
        raise ValueError("Wrong batch")
    return gzip.decompress(checked(folder / "raw.json.gz", meta["sha256"]))


def counts(table: dict) -> dict:
    return dict(Counter(r["status"] for seq in table.values() for r in seq.values()))


def collect(root: Path, pilot_only: bool, equity: bool = False) -> None:
    started = time.monotonic()
    hashes, dates = inputs()
    groups = batches(hashes)
    if equity:
        checked(PLAN.with_name("ASOF.md"), ASOF)
        root = root / "shares"
    table = {}
    for i, codes in enumerate(groups[:1] if pilot_only else groups):
        folder = root / f"batch_{i:02}"
        if folder.exists():
            raw = read_batch(folder, codes, dates, equity)
        else:
            if i == 0 and not pilot_only:
                raise ValueError("Run and inspect --pilot first")
            time.sleep(0.8)
            raw = fetch(codes, dates, equity=equity)
            (share_events if equity else parse)(raw, codes, dates)
            blob = gzip.compress(raw, mtime=0)
            folder.mkdir(parents=True, exist_ok=False)
            with (folder / "raw.json.gz").open("xb") as f:
                f.write(blob)
            _write_new(
                folder / "source.json",
                {
                    **metadata(codes, dates, equity),
                    "fetched_at": datetime.now(UTC).isoformat(),
                    "sha256": sha256(blob).hexdigest(),
                },
            )
        part = (equity_snapshot if equity else snapshot)(codes, dates, hashes, raw)
        print(i, codes, counts(part), flush=True)
        if i == 0:
            check_pilot(part, equity)
        table.update(part)
    summary = {
        "plan": ASOF if equity else PIN,
        "groups": len(table),
        "dates": dates,
        "coverage": counts(table),
        "usage": usage(started),
    }
    path = root / ("pilot.json" if pilot_only else "coverage.json")
    if not path.exists():
        _write_new(path, summary)
    print(summary["coverage"], summary["usage"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--pilot", action="store_true")
    parser.add_argument("--equity", action="store_true")
    args = parser.parse_args()
    collect(args.output, args.pilot, args.equity)
