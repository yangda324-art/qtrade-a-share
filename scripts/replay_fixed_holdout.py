"""Annual frozen lists; same isolated, audited, single-start batch engine as Phase 4."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

from scripts import replay_fixed_validation as base
from scripts import score_fixed_holdout as h
from scripts import score_fixed_ytd as ytd
from scripts.score_fixed_holdout import f, save
from scripts.study_elastic_market import payment

LOCKS = {
    "2025": "861875b292b02728a3e6937454c946690b1f9c40703844be9e2110653e583259",
    "2026": "8822ce70732ab666385466341a231111a4338a07f99e4cbb33291ecc56912fac",
}
YTD = h.PLAN.with_name("ytd.patch")


def launch(command: list[str]) -> None:
    with tempfile.TemporaryDirectory(prefix="holdout_") as tmp:
        work = Path(tmp)
        base.workspace.stage_engine(work)
        for patch in (base.PATCH, YTD):
            subprocess.run(["git", "apply", str(patch)], cwd=work, check=True)
        env = dict(
            os.environ,
            PYTHONPATH=os.pathsep.join([str(work / "src"), str(f.raw.ROOT)]),
            HOLDOUT_ROOT=tmp,
        )
        subprocess.run([sys.executable, "-B", *command], env=env, cwd=f.raw.ROOT, check=True)


def read_plans(year: str) -> dict:
    root = h.OUT / year
    data = json.loads(f.checked(root / "plans.json", LOCKS[year]).read_text())
    plans = data["plans"]
    if (
        data["plan"] != h.PIN
        or data["year"] != year
        or list(plans) != f.MODELS
        or data["script"] != f.raw.fingerprint(Path(h.__file__))
    ):
        raise ValueError("Frozen model mismatch")
    for day, info in data["signals"].items():
        with np.load(f.checked(root / (day + ".npz"), info["sha256"]), allow_pickle=False) as block:
            codes, scores = block["codes"], block["scores"]
        for m, col in zip(f.MODELS, scores.T, strict=True):
            if plans[m][day] != codes[np.lexsort((codes, -col))[:20]].tolist():
                raise ValueError("Target changed")
    return plans


def prepare(panel: f.stage.Panel, events: dict, listings: dict, plan: dict, year: str) -> tuple:
    days = panel.dates
    trading = [d for d in days if d.startswith(year)]
    order = {d: i for i, d in enumerate(days)}
    ids = {
        c: i for i, c in enumerate(panel.codes) if any(c in targets for targets in plan.values())
    }
    ends = {c: d for c, d in panel.endings.items() if c in ids and d <= trading[-1]}
    relevant = {
        (c, d) for t, ls in plan.items() for c in ls for d in days[order[t] + 1 : order[t] + 22]
    }
    actions, proof, hashes = {}, {}, {}
    for key, e in events.items():
        if key not in relevant:
            continue
        c, d = key
        i, j = ids[c], order[d]
        if panel.anomalies[i, j] or not e["notice"] <= e["record"] == days[j - 1]:
            raise ValueError("Unresolved distribution " + str(key))
        file = f.raw.OUT / "payments" / f"{c}_{year}.json.gz"
        if file.exists():
            entry = payment(c, d, e, hashes)
            if e["cash"] and entry["cash_pay_date"] not in trading:
                raise ValueError("Unsupported cash date")
        else:
            if e["bonus"] or (e["cap"] and key not in listings):
                raise ValueError("Unverified share listing " + str(key))
            entry = dict(
                event_id=c + ":" + d,
                code=c,
                record_date=e["record"],
                ex_date=d,
                cash_pay_date=None,
                bonus_listing_date=d if e["cap"] else None,
                cash_per_share_before_tax=str(e["cash"]),
                bonus_per_share=str(e["bonus"]),
                capitalization_per_share=str(e["cap"]),
            )
        actions[key] = entry
        proof[c + ":" + d] = dict(
            notice=e["notice"], listing_notice=listings.get(key), payment=entry["cash_pay_date"]
        )
    tape, unresolved = {}, {}
    for j in range(order[trading[0]] - 1, len(days)):
        d = days[j]
        rows = tape[d] = {}
        for c, i in ids.items():
            x = panel.bars[i, j]
            if d >= ends.get(c, "9999") or not np.isfinite(x[7]):
                if (c, d) in relevant and c not in ends:
                    raise ValueError(f"Missing target {c} {d}")
                continue
            if not np.isfinite(x[[0, 3, 4, 7, 8]]).all() or min(x[0], x[3], x[4]) <= 0:
                raise ValueError(f"Invalid price {c} {d}")
            if x[7] == 0:
                x = x.copy()
                x[5:7] = 0
            elif x[7] != 1 or not np.isfinite(x).all() or min(x[5:7]) <= 0:
                raise ValueError(f"Ambiguous activity {c} {d}")
            rows[c] = f.stage.market.row(c, d, x)
            if (c, d) not in actions and (panel.anomalies[i, j] or (c, d) in events):
                unresolved[c, d] = (float(panel.bars[i, j - 1, 3]), float(x[4]))
    return (
        (tape, list(actions.values()), ends, days, trading, plan),
        unresolved,
        dict(distributions=proof, payments=hashes, endings=ends),
    )


def inputs(year: str) -> tuple:
    plans = read_plans(year)
    if year == "2025":
        panel, events, _, _ = h.sources()
        equity = f.stage.market.m.reports(f.raw.OUT, "equity")
    elif year == "2026":
        panel, events, _, info, equity = ytd.inputs()
        if json.loads((h.OUT / year / "coverage.json").read_text()) != info:
            raise ValueError("YTD evidence drift")
    else:
        raise ValueError("Year outside experiment")
    listed = {
        (f.stage.market.issuer(r), r["LISTING_DATE"][:10]): r["NOTICE_DATE"][:10]
        for r in equity
        if r["LISTING_DATE"] and "转增股上市" in (r["CHANGE_REASON"] or "")
    }
    return panel, events, listed, plans


def run(year: str) -> None:
    from qtrade.backtest import batch_swing, size_diversification
    from qtrade.execution import historical_account
    from qtrade.risk import research_rules

    sys.addaudithook(f.stage._no_network)
    work = Path(os.environ["HOLDOUT_ROOT"]).resolve()
    for mod in (batch_swing, size_diversification, historical_account, research_rules):
        if not Path(mod.__file__).resolve().is_relative_to(work):
            raise RuntimeError("Requires isolated historical ledger")
    start = time.monotonic()
    dest = h.OUT / year / "replay"
    if dest.exists():
        raise FileExistsError("Year already launched")
    panel, events, listed, plans = inputs(year)
    batches = {m: prepare(panel, events, listed, p, year) for m, p in plans.items()}
    for args, _, _ in batches.values():
        days, plan = args[-2:]
        if (
            len(days) != {"2025": 243, "2026": 178}[year]
            or batch_swing.reserve_exit(days, plan) != plan
            or batch_swing.START != 3500000
            or float(batch_swing.CAP) != 0.8
        ):
            raise ValueError("Unexpected terms")
    dest.mkdir()
    files = {}
    for model in f.MODELS:
        args, unknown, proof = batches.pop(model)
        tape, actions, _, _, days, plan = args
        files[model + "_start.json"] = save(
            dest / (model + "_start.json"),
            dict(
                model=model,
                year=year,
                lock=LOCKS[year],
                plan=plan,
                evidence=proof,
                script=f.raw.fingerprint(Path(__file__)),
                patches=[f.raw.fingerprint(p) for p in (base.PATCH, YTD)],
            ),
        )
        stats, ledger = batch_swing.batch_replay(*args)
        files[model + "_ledger.json"] = save(dest / (model + "_ledger.json"), ledger)
        if "invalid" not in stats:
            unpaid, alerts = base.reconcile(ledger, actions, unknown)
            stats.update(
                unpaid=unpaid, alerts=alerts, total_cost=round(sum(stats["costs"].values()), 2)
            )
            ex = {(e["code"], e["ex_date"]) for e in actions}
            stats["audit"] = size_diversification.audit(ledger, stats, tape, ex, 20)
            stats["status"] = "unverified_reference" if alerts else "reconciled"
        files[model + "_summary.json"] = save(dest / (model + "_summary.json"), stats)
        print(
            year,
            model,
            {k: stats.get(k) for k in ("return", "drawdown", "sharpe", "alerts", "invalid")},
            flush=True,
        )
    usage = f.stage.usage(start)
    save(dest / "audit.json", dict(lock=LOCKS[year], files=files, usage=usage))
    print(usage)


if __name__ == "__main__" and len(sys.argv) == 2 and sys.argv[1] in LOCKS:
    launch(["-c", f"from scripts.replay_fixed_holdout import run; run('{sys.argv[1]}')"])
