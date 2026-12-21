"""No download, no trade execution. Separate as-of inputs from outcome evaluation."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import pandas as pd

from qtrade.backtest.crowding_shock import coverage, period, sufficient, summarize
from qtrade.strategies.research_crowding_shock import formation
from scripts.collect_size_transfer import scope
from scripts.study_financing_divergence import _load
from scripts.study_leverage_crowding import BASE, LABELS
from scripts.study_margin_dev import (
    CODE,
    ROOT,
    _write_new,
    archive,
    checked,
    fingerprint,
    history,
    limits,
    schedule,
    usage,
)

PARENT = ROOT / "data/research/ashare_leverage_crowding_v1"
PRIOR = "611b97d6e1efe6b4e4924e48a267efbb0eb7664c76e4100cd5bbbbdb8d9afa16"
DEBT = "06cce159a6c86e0a8da2fa7364ebd5f443737508151047ea11c53fadea5be8a8"
PLAN = "504464770afa0b3a960cf55e3dc1f641197448eddf7b2717c9e6ad0f55e35218"
FILES = CODE + [
    "src/qtrade/strategies/research_leverage.py",
    "src/qtrade/backtest/leverage_crowding.py",
    "scripts/study_leverage_crowding.py",
    "src/qtrade/strategies/research_crowding_shock.py",
    "src/qtrade/backtest/crowding_shock.py",
    "scripts/study_crowding_shock.py",
]


def prepare(folder: Path) -> None:
    start = time.monotonic()
    if folder.exists():
        raise FileExistsError(folder)
    prior = json.loads(checked(PARENT / "protocol.json", PRIOR))
    inputs = _load(PARENT / "formation.json.gz", prior["formation"])
    days, caps, windows = schedule()
    if sorted(inputs) != list(windows) or days[-1] != "2022-12-30":
        raise ValueError("Unexpected development dates")
    tape, _, actions, _, _, _ = history(days)
    frames, counts = {}, {}
    for t in windows:
        i = days.index(t)
        x, excluded = formation(
            days[i - 240 : i + 1], pd.DataFrame(**inputs[t]), caps[t], tape, actions
        )
        frames[t] = x.to_dict(orient="split")
        counts[t] = dict(excluded=excluded, **coverage(x))
    ok = sufficient(list(counts.values()))
    folder.mkdir(parents=True, exist_ok=False)
    proof = dict(
        plan=PLAN,
        prior=PRIOR,
        code=fingerprint(FILES),
        sufficient=ok,
        formation=archive(folder / "formation.json.gz", frames),
        audit=archive(folder / "audit.json.gz", counts),
        usage=usage(start),
    )
    _write_new(folder / "protocol.json", proof)
    print("Coverage", ok, proof["formation"], proof["usage"])


def score(folder: Path) -> None:
    start = time.monotonic()
    proof = json.loads((folder / "protocol.json").read_bytes())
    if (
        not proof["sufficient"]
        or proof["plan"] != PLAN
        or proof["prior"] != PRIOR
        or proof["code"] != fingerprint(FILES)
    ):
        raise ValueError("Insufficient sample or changed protocol")
    if (folder / "summary.json").exists() or (folder / "periods.json.gz").exists():
        raise FileExistsError(folder)
    frames = _load(folder / "formation.json.gz", proof["formation"])
    counts = _load(folder / "audit.json.gz", proof["audit"])
    prices = _load(
        BASE / "periods.json.gz", json.loads(checked(BASE / "summary.json", LABELS))["periods"]
    )
    debts = _load(
        PARENT / "periods.json.gz", json.loads(checked(PARENT / "summary.json", DEBT))["periods"]
    )
    days, _, windows = schedule()
    if any(sorted(m) != list(windows) for m in [frames, counts, prices, debts]):
        raise ValueError("Wrong label dates")
    extra = set(scope()[0])
    records = {}
    last = ""
    for k, t in enumerate(windows):
        j = days.index(t)
        x = pd.DataFrame(**frames[t])
        record = prices[t]
        if (
            record["entry"] != days[j + 1]
            or record["exit"] != days[j + 6]
            or not last < record["entry"] < record["exit"] < "2023"
            or set(record["labels"]) - set(counts[t]["excluded"]) != set(x.index)
        ):
            raise ValueError("Unmatched future window")
        last = record["exit"]
        later = None
        if k + 1 < len(windows):
            if debts[t]["debt_end"] != days[j + 4]:
                raise ValueError("Unexpected debt window")
            later = debts[t]["contraction"]["later"]
        y = pd.Series(record["labels"], dtype=float).reindex(x.index)
        records[t] = dict(entry=record["entry"], exit=last, **period(x, y, later, extra))
    result = summarize(records)
    result.update(
        labels=LABELS,
        debt_source=DEBT,
        periods=archive(folder / "periods.json.gz", records),
        replayed=False,
        usage=usage(start),
    )
    _write_new(folder / "summary.json", result)
    print("Passed", result["passed"], result["checks"], result["usage"])


if __name__ == "__main__":
    limits()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("prepare", "score"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    checked(ROOT / "research/ashare_crowding_shock_v1/PLAN.md", PLAN)
    (prepare if args.stage == "prepare" else score)(args.output)
