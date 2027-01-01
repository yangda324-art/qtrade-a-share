"""Authorized follow-up: only Ridge and Elastic Net, without altering the original gate."""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from scripts import replay_fixed_validation as base

f = base.f
OUT = f.OUT / "exploratory"
EXTRA = ("ridge", "elastic")
ORIGINAL = {
    "equal": (
        "46988b2d670001feb26a9f6474b03e17d3bdaaf1bb249ac3a15a8b3243a49474",
        "44ded59de3efc6a0e3858c5d64037a422b980d88dd898aa3df0f53e9d86ae18c",
    ),
    "ols": (
        "89f2d4f5f421b7379ed6fde3e4bea46fd3111fdc07b6b7d70475bc4b593295e2",
        "7bc8dbbc7d74460780d2a82bc2d8f93f4685d5640f60fef92b3f46bb550de7f8",
    ),
}
START = 3_500_000


def plans() -> tuple[dict, dict]:
    manifest, clock, _ = f.protocol()
    days = json.loads(
        f.checked(f.PANEL / "calendar.json", manifest["outputs"]["calendar.json"]).read_text()
    )["sessions"]
    previous = base.schedules(f.OUT, clock, days)
    if tuple(previous) != tuple(ORIGINAL) or tuple(f.MODELS) != (*ORIGINAL, *EXTRA):
        raise ValueError("Unexpected original eligibility or model order")
    for model, (ledger, summary) in ORIGINAL.items():
        folder = f.OUT / "replay"
        start = json.loads((folder / f"{model}_start.json").read_text())
        f.checked(Path(base.__file__), start["script"])
        f.checked(base.PATCH, start["patch"])
        f.checked(folder / f"{model}_summary.json", summary)
        old = json.loads(f.checked(folder / f"{model}_ledger.json", ledger).read_text())
        if old["schedule"] != previous[model] or start["plan"] != previous[model]:
            raise ValueError("Changed original schedule")
    result = {m: {} for m in EXTRA}
    for day, targets in previous["equal"].items():
        if not targets:
            for plan in result.values():
                plan[day] = []
            continue
        with np.load(f.OUT / (day + ".npz"), allow_pickle=False) as data:
            codes, scores = data["codes"], data["scores"]
        for name, plan in result.items():
            order = np.lexsort((codes, -scores[:, f.MODELS.index(name)]))
            plan[day] = codes[order[:20]].tolist()
    return manifest, result


def save(path: Path, data: dict) -> str:
    with path.open("x") as stream:
        json.dump(data, stream, allow_nan=False)
    return f.raw.fingerprint(path)


def run() -> None:
    from qtrade.backtest import batch_swing, size_diversification
    from qtrade.execution import historical_account

    sys.addaudithook(f.stage._no_network)
    work = Path(os.environ["VALIDATION_TEMP"]).resolve()
    for mod in (batch_swing, size_diversification, historical_account):
        if not Path(mod.__file__).resolve().is_relative_to(work):
            raise RuntimeError("Requires isolated replay engine")
    if OUT.exists():
        raise FileExistsError("Refusing to repeat the two exploratory runs")
    start = time.monotonic()
    manifest, targets = plans()
    prepared = {m: base.prepare(manifest, targets[m]) for m in EXTRA}
    OUT.mkdir()
    files = {}
    for m in EXTRA:
        args, unresolved, evidence = prepared.pop(m)
        tape, actions, _, _, trading, plan = args
        if (
            len(trading) != 242
            or batch_swing.reserve_exit(trading, plan) != plan
            or batch_swing.START != START
        ):
            raise ValueError("Unexpected replay settings")
        paths = [OUT / f"{m}_{key}.json" for key in ("start", "ledger", "summary")]
        files[paths[0].name] = save(
            paths[0],
            dict(
                model=m,
                original_passed=False,
                exploratory=True,
                gate=base.GATE,
                plan=plan,
                inputs=evidence,
                script=f.raw.fingerprint(Path(__file__)),
                base=f.raw.fingerprint(Path(base.__file__)),
                patch=f.raw.fingerprint(base.PATCH),
            ),
        )
        stats, ledger = batch_swing.batch_replay(*args)
        files[paths[1].name] = save(paths[1], ledger)
        if "invalid" in stats:
            save(paths[2], stats)
            raise ValueError(f"{m} invalid: {stats['invalid']}")
        recv, alerts = base.reconcile(ledger, actions, unresolved)
        stats.update(unpaid=recv, alerts=alerts, total_cost=round(sum(stats["costs"].values()), 2))
        ex = {(e["code"], e["ex_date"]) for e in actions}
        stats["audit"] = size_diversification.audit(ledger, stats, tape, ex, 20)
        stats["status"] = "unverified_reference" if alerts else "reconciled"
        files[paths[2].name] = save(paths[2], stats)
        print(
            m,
            {
                k: stats[k]
                for k in ("return", "drawdown", "sharpe", "total_cost", "status", "alerts")
            },
            flush=True,
        )
    usage = f.stage.usage(start)
    save(
        OUT / "audit.json",
        dict(gate=base.GATE, original=ORIGINAL, exploratory=EXTRA, outputs=files, usage=usage),
    )
    print(usage)


def curves(marks: list[dict], sessions: list[str]) -> pd.DataFrame:
    frame = pd.DataFrame(marks).set_index("date")
    if frame.index.tolist() != sessions or not frame.index.is_unique:
        raise ValueError("Mismatched trading dates")
    nav = frame.net_assets.to_numpy(dtype=float)
    if not np.isfinite(nav).all() or (nav <= 0).any():
        raise ValueError("Invalid daily NAV")
    peak = np.maximum.accumulate(np.r_[START, nav])[1:]
    return pd.DataFrame(
        dict(nav=nav, cumulative=nav / START - 1, drawdown=nav / peak - 1), index=frame.index
    )


def compare() -> tuple[pd.DataFrame, pd.DataFrame]:
    f.checked(f.OUT / "validation.json", base.GATE)
    audit = json.loads((OUT / "audit.json").read_text())
    if audit["gate"] != base.GATE or tuple(audit["exploratory"]) != EXTRA:
        raise ValueError("Not the authorized comparison")
    manifest, _, _ = f.protocol()
    calendar = f.checked(f.PANEL / "calendar.json", manifest["outputs"]["calendar.json"])
    sessions = [d for d in json.loads(calendar.read_text())["sessions"] if d.startswith("2024")]
    lines, rows = [], []
    for model in f.MODELS:
        folder = f.OUT / "replay" if model in ORIGINAL else OUT
        ledger, summary = (folder / f"{model}_{key}.json" for key in ("ledger", "summary"))
        lh, sh = (
            ORIGINAL[model]
            if model in ORIGINAL
            else (audit["outputs"][ledger.name], audit["outputs"][summary.name])
        )
        stats = json.loads(f.checked(summary, sh).read_text())
        data = json.loads(f.checked(ledger, lh).read_text())
        line = curves(data["marks"], sessions)
        if not np.allclose(
            [line.cumulative.iloc[-1], -line.drawdown.min()],
            [stats["return"], stats["drawdown"]],
            rtol=0,
            atol=1e-12,
        ):
            raise ValueError("Summary mismatch for " + model)
        rows.append(
            dict(
                model=model,
                original_passed=model in ORIGINAL,
                trough=line.drawdown.idxmin(),
                **{
                    k: stats[k]
                    for k in (
                        "status",
                        "return",
                        "drawdown",
                        "sharpe",
                        "sortino",
                        "annual_vol",
                        "win_rate",
                        "exposure",
                        "turnover",
                        "cycles",
                        "fills",
                        "total_cost",
                        "net",
                        "dividends",
                        "unpaid",
                        "delisted_cycles",
                    )
                },
            )
        )
        lines.append(line.add_prefix(model + "_"))
    return pd.concat(lines, axis=1), pd.DataFrame(rows)


if __name__ == "__main__":
    base.launch(["-c", "from scripts.explore_fixed_validation import run; run()"])
