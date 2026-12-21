"""Offline, development-only test. Freeze all inputs before joining outcomes."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import pandas as pd

from qtrade.backtest.leverage_crowding import period, summarize
from qtrade.data.research_leverage import endpoint
from qtrade.strategies.research_leverage import formation
from scripts.collect_margin_dev import OUT
from scripts.collect_size_transfer import scope
from scripts.study_financing_divergence import SOURCE, _load
from scripts.study_margin_dev import (
    ROOT,
    Evidence,
    _write_new,
    archive,
    checked,
    fingerprint,
    limits,
    schedule,
    usage,
)

BASE = ROOT / "data/research/ashare_financing_divergence_v1"
PRIOR = "499424d49b5e6ae1fbf9687b3ea172779730e72b53be882d935b59e16e4998f1"
LABELS = "87abd6fc9533da64146aabed8e23e8469aea0478b4e7ea27f99e032438ace1d5"
PLAN = "8a54a682b6e71dce0e71a762b5abf6320ff781ba1344582a46f74a07468c9a99"
FILES = [
    "src/qtrade/data/research_leverage.py",
    "src/qtrade/strategies/research_leverage.py",
    "src/qtrade/backtest/leverage_crowding.py",
    "scripts/study_leverage_crowding.py",
]


def _reader():
    meta = json.loads(checked(OUT / "study/protocol.json", SOURCE))
    sources = _load(OUT / "study/sources.json.gz", meta["sources_sha256"])
    store = Evidence()
    if store.windows != meta["windows"]:
        raise ValueError("Unexpected dates")

    def read(kind: str, day: str) -> bytes:
        body = store.read(kind, day)
        key = f"{kind}_{day}"
        if store.used[key]["sha256"] != sources[key]["sha256"]:
            raise ValueError("Exchange source changed")
        return body

    return read


def prepare(folder: Path) -> None:
    start = time.monotonic()
    if folder.exists():
        raise FileExistsError(folder)
    prior = json.loads(checked(BASE / "protocol.json", PRIOR))
    if (
        not prior["sufficient"]
        or prior["source"] != SOURCE
        or fingerprint(list(prior["code"])) != prior["code"]
    ):
        raise ValueError("Unexpected input provenance")
    inputs = _load(BASE / "formation.json.gz", prior["formation"])
    _, _, windows = schedule()
    if sorted(inputs) != list(windows):
        raise ValueError("Unexpected input dates")
    read = _reader()
    frames = {}
    n = 0
    for t, w in windows.items():
        x = formation(pd.DataFrame(**inputs[t]), endpoint(read, w[0]), endpoint(read, w[-1]))
        if len(x) < 60 or min(x.sh.sum(), len(x) - x.sh.sum()) < 10:
            raise ValueError("Small cohort")
        n += len(x)
        frames[t] = x.to_dict(orient="split")
    if n != 4007:
        raise ValueError("Incomplete panel")
    folder.mkdir(exist_ok=False, parents=True)
    proof = dict(
        prior=PRIOR,
        plan=PLAN,
        code=fingerprint(FILES),
        n=n,
        formation=archive(folder / "formation.json.gz", frames),
        usage=usage(start),
    )
    _write_new(folder / "protocol.json", proof)
    print(n, proof["formation"], proof["usage"])


def score(folder: Path) -> None:
    start = time.monotonic()
    proof = json.loads((folder / "protocol.json").read_bytes())
    if proof["prior"] != PRIOR or proof["plan"] != PLAN or proof["code"] != fingerprint(FILES):
        raise ValueError("Frozen code or inputs changed")
    if (folder / "summary.json").exists() or (folder / "periods.json.gz").exists():
        raise FileExistsError(folder)
    inputs = _load(folder / "formation.json.gz", proof["formation"])
    summary = json.loads(checked(BASE / "summary.json", LABELS))
    labels = _load(BASE / "periods.json.gz", summary["periods"])
    days, _, windows = schedule()
    extra = set(scope()[0])
    read = _reader()
    dates = list(windows)
    if sorted(inputs) != dates or sorted(labels) != dates:
        raise ValueError("Unexpected dates")
    records = {}
    last = ""
    for k, t in enumerate(dates):
        i = days.index(t)
        x = pd.DataFrame(**inputs[t])
        record = labels[t]
        if (
            record["entry"] != days[i + 1]
            or record["exit"] != days[i + 6]
            or not last < record["entry"] < record["exit"] < "2023"
            or set(x.index) != set(record["labels"])
        ):
            raise ValueError("Wrong window or label universe")
        last = record["exit"]
        y = pd.Series(record["labels"]).loc[x.index]
        next_day = None
        later = None
        if k + 1 < len(dates):
            next_day = windows[dates[k + 1]][0]
            if next_day != days[i + 4] or windows[t][-1] != days[i - 1]:
                raise ValueError("Debt endpoint misaligned")
            later = endpoint(read, next_day)
        records[t] = dict(
            entry=record["entry"], exit=last, debt_end=next_day, **period(x, y, later, extra)
        )
    result = summarize(records)
    result.update(
        labels=LABELS,
        periods=archive(folder / "periods.json.gz", records),
        usage=usage(start),
        replayed=False,
    )
    _write_new(folder / "summary.json", result)
    print(result["passed"], result["checks"], result["usage"])


if __name__ == "__main__":
    limits()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("prepare", "score"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    checked(ROOT / "research/ashare_leverage_crowding_v1/PLAN.md", PLAN)
    (prepare if args.stage == "prepare" else score)(args.output)
