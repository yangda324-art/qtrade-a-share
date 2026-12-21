"""Lock a single stability signal, then test it on local 2021-22 labels. No replay."""

from __future__ import annotations

import argparse
import gzip
import json
import time
from pathlib import Path

from scripts.study_margin_dev import (
    CAL,
    CAP,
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
from scripts.study_size_review import PANEL

PLAN = "c917b62c0da41a2a7434adc9b8f9250017065f1a34080645a3f8eb52742d1dca"
FILES = [
    "scripts/study_volume_stability.py",
    "src/qtrade/strategies/research_volume_stability.py",
    "src/qtrade/backtest/volume_stability.py",
    "scripts/study_margin_dev.py",
    "scripts/collect_margin_dev.py",
    "scripts/collect_size_transfer.py",
    "scripts/audit_size_transfer.py",
    "src/qtrade/data/research_smc_search_inputs.py",
    "src/qtrade/strategies/research_signal_alpha.py",
    "src/qtrade/strategies/research_volatility.py",
    "src/qtrade/backtest/turnover_alpha.py",
    "src/qtrade/backtest/monthly_selection.py",
]


def run(out: Path) -> None:
    limits()
    started = time.monotonic()
    from qtrade.backtest.volume_stability import evaluate, summarize, windows
    from qtrade.strategies.research_volume_stability import formation
    from scripts.audit_size_transfer import RIGHTS

    if out.exists():
        raise FileExistsError(out)
    checked(ROOT / "research/ashare_volume_stability_v1/PLAN.md", PLAN)
    days, caps, _ = schedule()
    horizons = windows(days, caps)
    tape, events, actions, endings, market, original = history(days)
    locked = {}
    for t, h in horizons.items():
        j = days.index(t)
        window = days[j - 240 : j + 1]
        if RIGHTS[0] in caps[t] and window[1] <= RIGHTS[1] <= h[-1]:
            raise ValueError("Paid rights issue in an active window")
        x = formation(window, tape, actions, market, caps[t])
        target = x["score"].sort_index().nlargest(20).index.tolist()
        locked[t] = dict(panel=x.to_dict(orient="split"), target=target)

    out.mkdir(parents=True, exist_ok=False)
    pin = archive(out / "formation.json.gz", locked)
    proof = dict(
        plan=PLAN,
        code=fingerprint(FILES),
        calendar=CAL,
        caps=CAP,
        panel=PANEL,
        historical_only=True,
        cutoff=days[-1],
        formation_sha256=pin,
        horizons=horizons,
    )
    _write_new(out / "protocol.json", proof)
    print("Locked", len(locked), pin, flush=True)
    sealed = json.loads(gzip.decompress(checked(out / "formation.json.gz", pin)))
    records = evaluate(sealed, horizons, tape, events, endings, original)
    stats = summarize(records)
    stats.update(
        formation_sha256=pin,
        periods_sha256=archive(out / "periods.json.gz", records),
        usage=usage(started),
        replayed=False,
    )
    _write_new(out / "summary.json", stats)
    print(stats["passed"], stats["checks"], stats["usage"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    run(parser.parse_args().output)
