"""Post-freeze diagnostic only: reconcile SSE share flows without changing the protocol."""

from __future__ import annotations

import gzip
import json
from pathlib import Path

from qtrade.data.research_margin_pilot import _int, shanghai
from scripts.collect_margin_dev import OUT, Evidence
from scripts.study_margin_dev import PLAN, _write_new, checked, limits


def reconcile(window: list[str], balances: dict, store: Evidence) -> list[dict]:
    names = {c for c in balances if c.startswith("sh.")}
    previous = {}
    differences = []
    for day in window:
        raw = store.read("sh", day)
        current, _ = shanghai(day, raw)
        if not names.issubset(current):
            raise ValueError("Missing eligible name")
        for row in json.loads(raw)["result"]:
            code = "sh." + row["stockCode"]
            if code not in names:
                continue
            if not previous:
                if current[code] != balances[code][0]:
                    raise ValueError("Start balance mismatch")
                continue
            sold, repaid = _int(row["rqmcl"]), _int(row["rqchl"])
            diff = current[code] - previous[code] - sold + repaid
            if diff:
                differences.append(
                    dict(
                        code=code,
                        day=day,
                        before=previous[code],
                        after=current[code],
                        sold=sold,
                        repaid=repaid,
                        difference=diff,
                    )
                )
        previous = current
    if any(previous[c] != balances[c][1] for c in names):
        raise ValueError("End balance mismatch")
    return differences


def run(folder: Path) -> None:
    limits()
    import numpy as np
    import pandas as pd

    from qtrade.backtest.margin_dev import interval, partial, tail

    protocol = json.loads((folder / "protocol.json").read_bytes())
    summary = json.loads((folder / "summary.json").read_bytes())
    store = Evidence()
    if protocol["plan"] != PLAN or protocol["windows"] != store.windows:
        raise ValueError("Unexpected study")

    def load(name: str, manifest: dict) -> dict:
        return json.loads(
            gzip.decompress(checked(folder / (name + ".json.gz"), manifest[name + "_sha256"]))
        )

    audit = load("audit", protocol)
    inputs = load("formation", summary)
    periods = load("periods", summary)
    sources = load("sources", protocol)
    results = {}
    for t, window in store.windows.items():
        r = audit[t]
        differences = reconcile(window, r["balances"], store)
        excluded = sorted({row["code"] for row in differences})
        x = pd.DataFrame(**inputs[t]).drop(excluded)
        y = pd.Series(periods[t]["future"]).loc[x.index]
        results[t] = dict(
            checks=5 * r["sh"],
            mismatches=differences,
            excluded=excluded,
            n=len(x),
            partial=partial(x, y),
            **tail(x.score, y),
        )
    if any(sources[k]["sha256"] != proof["sha256"] for k, proof in store.used.items()):
        raise ValueError("Different source")
    values = np.array([r["partial"] for r in results.values()])
    report = dict(
        post_hoc_only=True,
        periods_sha256=summary["periods_sha256"],
        checks=sum(r["checks"] for r in results.values()),
        errors=sum(len(r["mismatches"]) for r in results.values()),
        excluded=sum(len(r["excluded"]) for r in results.values()),
        partial=float(values.mean()),
        ci95=interval(values),
        spread=float(np.mean([r["spread"] for r in results.values()])),
    )
    print(report)
    _write_new(folder / "sse_checks.json", dict(**report, dates=results))


if __name__ == "__main__":
    run(OUT / "study")
