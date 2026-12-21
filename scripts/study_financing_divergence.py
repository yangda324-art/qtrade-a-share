"""Two-stage offline financing divergence study. Neither stage fetches prices or trades."""

from __future__ import annotations

import argparse
import gzip
import json
import time
from pathlib import Path

from scripts.collect_margin_dev import OUT
from scripts.study_margin_dev import (
    CODE,
    ROOT,
    Evidence,
    _write_new,
    archive,
    checked,
    fingerprint,
    history,
    limits,
    schedule,
    usage,
)

PLAN = "f64121558929596066a4cebe0a8d7711254170b8f3e8674b194bb494d54d6e63"
SOURCE = "542ecc2966c7dc049e4cb0348eb7afbe6a546a1ab8ff96be9461bdb1cf615f6b"
FILES = CODE + [
    "src/qtrade/data/research_financing.py",
    "src/qtrade/strategies/research_financing.py",
    "src/qtrade/backtest/financing_divergence.py",
    "scripts/study_financing_divergence.py",
]


def _load(path: Path, digest: str) -> dict:
    return json.loads(gzip.decompress(checked(path, digest)))


def prepare(folder: Path) -> None:
    from qtrade.backtest.financing_divergence import sufficient, support
    from qtrade.data.research_financing import daily_tables, select
    from qtrade.strategies.research_financing import formation

    start = time.monotonic()
    if folder.exists():
        raise FileExistsError(folder)
    prior = OUT / "study"
    meta = json.loads(checked(prior / "protocol.json", SOURCE))
    prev = _load(prior / "audit.json.gz", meta["audit_sha256"])
    sources = _load(prior / "sources.json.gz", meta["sources_sha256"])
    days, caps, windows = schedule()
    if windows != meta["windows"] or days[-1] != "2022-12-30":
        raise ValueError("Development calendar changed")
    store = Evidence()
    tape, _, actions, _, market, _ = history(days)
    audit, locked, counts = {}, {}, {}
    for t, window in windows.items():
        tables = {d: daily_tables(store.read, d, d in store.ends) for d in window}
        buys, excluded = select(window, tables, caps[t], prev[t], tape)
        j = days.index(t)
        panel = formation(days[j - 240 : j + 1], tape, actions, market, caps[t], buys)
        locked[t] = panel.to_dict(orient="split")
        counts[t] = support(panel)
        audit[t] = dict(window=window, excluded=excluded, **counts[t])
    if set(store.used) != set(sources) or any(
        r["sha256"] != sources[k]["sha256"] for k, r in store.used.items()
    ):
        raise ValueError("Sources changed")
    folder.mkdir(parents=True, exist_ok=False)
    proof = dict(
        plan=PLAN,
        source=SOURCE,
        code=fingerprint(FILES),
        audit=archive(folder / "audit.json.gz", audit),
        formation=archive(folder / "formation.json.gz", locked),
        sufficient=sufficient(counts),
        usage=usage(start),
    )
    _write_new(folder / "protocol.json", proof)
    print("Data:", proof["sufficient"], proof["usage"], "dates", len(counts))
    print({k: sum(v[k] for v in counts.values()) for k in counts[min(counts)]})


def score(folder: Path) -> None:
    from qtrade.backtest.financing_divergence import evaluate, summarize

    start = time.monotonic()
    meta = json.loads((folder / "protocol.json").read_bytes())
    if (
        not meta["sufficient"]
        or meta["plan"] != PLAN
        or meta["source"] != SOURCE
        or meta["code"] != fingerprint(FILES)
    ):
        raise ValueError("Coverage failed or frozen protocol changed")
    if (folder / "periods.json.gz").exists() or (folder / "summary.json").exists():
        raise FileExistsError(folder)
    locked = _load(folder / "formation.json.gz", meta["formation"])
    audit = _load(folder / "audit.json.gz", meta["audit"])
    days, _, windows = schedule()
    if sorted(locked) != sorted(windows) or sorted(audit) != sorted(windows):
        raise ValueError("Incomplete or extra signal dates")
    tape, events, _, endings, _, original = history(days)
    records = evaluate(locked, days, tape, events, endings, original)
    stats = summarize(records)
    stats.update(
        periods=archive(folder / "periods.json.gz", records), usage=usage(start), replayed=False
    )
    _write_new(folder / "summary.json", stats)
    print("Passed:", stats["passed"], stats["checks"], stats["usage"])


if __name__ == "__main__":
    limits()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("prepare", "score"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    checked(ROOT / "research/ashare_financing_divergence_v1/PLAN.md", PLAN)
    (prepare if args.stage == "prepare" else score)(args.output)
