"""One offline 2024 sensitivity. Never edit the reference engine, records or ranking."""

from __future__ import annotations

import gzip
import importlib.util
import json
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from types import ModuleType

from qtrade.execution.historical_account import number
from qtrade.execution.historical_swing import SwingAccount
from scripts import report_elastic_history as report
from scripts import study_elastic_history as st

OUT = st.OUT / "zero_recovery"
REF = st.RUN / "2024"
ROOT = st.old.ROOT
PATCH = "research/ashare_elastic_transfer_history_v1/zero_recovery.patch"
PATCH_HASH = "4b72ff6f6d64a178346b447c65d4bdc947e484ceb41c27aa02fc252f42edae38"
FAILURE_HASH = "e71361d8968b54cce55372c533cb353edd21859573dd49832f02ac9dd2b43ec3"
READY_HASH = "700cdf3f870ebc7a6c9929a363150ce71142064855e72c2ad7a3eb1eeb1f41ad"
CODE, DATE, QTY = "sh.600297", "2024-08-28", 104800
LOSS = dict(
    date=DATE,
    kind="delisting_zero_recovery",
    code=CODE,
    quantity=QTY,
    cash=0,
    fee=0,
    last_value=81744,
    recovery=0,
)


def write_off(a: SwingAccount, pending: set, prior: dict, endings: dict) -> None:
    """Extinguish only this claim for scenario valuation, not as an exchange fill."""
    r = prior[CODE]
    if (
        a.day != DATE
        or endings.get(CODE) != DATE
        or CODE not in pending
        or a.quantity(CODE) != QTY
        or r["session_date"] != "2024-08-27"
        or r["vendor_trade_status"] != "0"
        or number(r["close"]) * QTY != LOSS["last_value"]
        or any(f["code"] == CODE for f in a.fractions)
        or any(c["action"].code == CODE and not c["paid"] for c in a.claims.values())
    ):
        raise ValueError("Unexpected delisting or unsettled rights")
    cycle = a.cycles[a.active_cycles[CODE]]
    if (
        cycle["opened"] != "2024-07-05"
        or cycle["buys"] != number("103778.98")
        or cycle["sells"]
        or cycle["dividends"]
        or cycle["closed"]
    ):
        raise ValueError("Not the original suspended position")
    # The purchase already reduced cash. Only the remaining market value disappears.
    cycle["closed"] = DATE
    del a.lots[CODE], a.active_cycles[CODE]
    pending.remove(CODE)
    a.journal.append(LOSS.copy())


def isolated() -> tuple[ModuleType, ModuleType]:
    """Run only temporary copies of the ledger and independent daily auditor."""
    with tempfile.TemporaryDirectory(prefix="elastic_zero_") as tmp:
        paths = [Path(tmp) / f"{name}.py" for name in ("batch_swing", "size_diversification")]
        for file in paths:
            shutil.copyfile(ROOT / "src/qtrade/backtest" / file.name, file)
        subprocess.run(
            ["git", "apply", "-"],
            input=st.old.checked(ROOT / PATCH, PATCH_HASH),
            cwd=tmp,
            check=True,
        )
        modules = []
        for file in paths:
            spec = importlib.util.spec_from_file_location("stress_" + file.stem, file)
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            modules.append(module)
        return modules[0], modules[1]


def original() -> dict:
    status = json.loads((REF / "original_status.json").read_bytes())
    obj = json.loads(gzip.decompress(st.old.checked(REF / "elastic.json.gz", FAILURE_HASH)))
    if (
        obj["stats"] != {"invalid": f"unknown_position:{DATE}:{CODE}"}
        or obj["stats"] != status["failure"]
        or status["sha256"]["elastic"] != FAILURE_HASH
        or len(obj["ledger"]["marks"]) != 159
    ):
        raise ValueError("Original interruption changed")
    return obj["ledger"]


def prefix(ledger: dict, initial: dict) -> None:
    for key in ("marks", "journal", "attempts"):
        if [e for e in ledger[key] if e["date"] < DATE] != initial[key]:
            raise ValueError("History changed before delisting: " + key)
    if (
        ledger["schedule"] != initial["schedule"]
        or ledger["runoff"] != initial["runoff"]
        or [e for e in ledger["journal"] if e["kind"] == LOSS["kind"]] != [LOSS]
        or any(
            e["code"] == CODE and e["date"] >= DATE and e != LOSS
            for e in ledger["journal"] + ledger["attempts"]
        )
    ):
        raise ValueError("Unexpected change to plan, recovery or orders")


def inputs() -> tuple:
    st.verify_reference()
    st.cross.locks()
    manifest = json.loads(st.old.checked(st.OUT / "ready.json", READY_HASH))
    reg = json.loads((st.RUN / "registration.json").read_bytes())
    s = manifest["settings"]
    if (
        reg != {"sha256": READY_HASH, "max_starts": 4}
        or s["weights"] != st.cross.WEIGHTS
        or s["refit"]
        or s["roster"] != st.old.ROSTER
        or s["files"] != st.cross.fingerprint(st.CODE)
    ):
        raise ValueError("Freeze changed")
    ev = manifest["proof"]["2024"]
    src, days, audit = st.load("2024")
    if audit != ev["audit"] or src[5][CODE] != DATE or days[159] != DATE:
        raise ValueError("Market data drift")
    f = st.OUT / "2024"
    st.old.checked(f / "periods.csv", ev["periods"])
    plans = json.loads(gzip.decompress(st.old.checked(f / "signals.json.gz", ev["signals"])))[
        "plans"
    ]
    st.validate_plans(plans, st.schedule("2024", src[0]), days)
    if plans["elastic"] != original()["schedule"]:
        raise ValueError("Frozen schedule mismatch")
    meta = dict(
        year=2024,
        model="elastic",
        refit=False,
        max_starts=1,
        previous="NO_GO",
        scenario=LOSS,
        original=FAILURE_HASH,
        registration=READY_HASH,
        signals=ev["signals"],
        weights=s["weights"],
        files=st.cross.fingerprint(
            [
                PATCH,
                "scripts/stress_elastic_history.py",
                "src/qtrade/backtest/batch_swing.py",
                "src/qtrade/backtest/size_diversification.py",
            ]
        ),
    )
    return src, days, plans["elastic"], meta


def settle(obj: dict, src: tuple, days: list, auditor: ModuleType) -> tuple:
    ledger, stats = obj["ledger"], obj["stats"]
    if "invalid" in stats:
        raise ValueError(stats["invalid"])
    prefix(ledger, original())
    st.confirm_flat("2024", ledger, json.loads((st.OUT / "review.json").read_bytes()))
    if any(
        a["side"] != "sell"
        for a in ledger["attempts"]
        if a["date"] > ledger["runoff"]["exit_signal"]
    ):
        raise ValueError("Unexpected entry during liquidation")
    result = stats | dict(
        ending_assets=ledger["marks"][-1]["net_assets"],
        total_cost=round(sum(stats["costs"].values()), 2),
    )
    result["audit"] = auditor.audit(ledger, result, src[2], set(src[4]), 20)
    rows, bounds = report.daily(ledger["marks"], days, result)
    before, after = ledger["marks"][158:160]
    if before["cash"] != after["cash"] or any(a["date"] == DATE for a in ledger["attempts"]):
        raise ValueError("Unexpected cash change or order on delisting day")
    return result, rows, bounds


def main(mode: str) -> None:
    st.limits()
    st.pa.set_cpu_count(1)
    st.pa.set_io_thread_count(1)
    started = time.monotonic()
    engine, auditor = isolated()
    src, days, plan, meta = inputs()
    if mode == "check":
        print(meta, len(days), st.usage(started))
        return
    if mode == "run":
        OUT.mkdir(exist_ok=False)
        st._write_new(OUT / "started.json", meta)
        calendar, _, tape, _, active, endings, _ = src
        stats, ledger = engine.batch_replay(
            tape, list(active.values()), endings, calendar, days, plan, write_off=write_off
        )
        digest = st.base.archive(OUT / "elastic.json.gz", dict(stats=stats, ledger=ledger))
        st._write_new(OUT / "receipt.json", dict(sha256=digest, **st.usage(started)))
    elif mode != "verify":
        raise ValueError("Expected check, run or verify")
    if json.loads((OUT / "started.json").read_bytes()) != meta:
        raise ValueError("Changed registration")
    digest = json.loads((OUT / "receipt.json").read_bytes())["sha256"]
    obj = json.loads(gzip.decompress(st.old.checked(OUT / "elastic.json.gz", digest)))
    result, rows, bounds = settle(obj, src, days, auditor)
    st.verify_reference()
    st.cross.locks()
    print(digest, result, bounds, st.usage(started))
    if mode == "run":
        st._write_new(
            OUT / "summary.json", dict(annual=result, bounds=bounds, sha256=digest, **meta)
        )
        report.save(OUT / "daily.csv", rows)


if __name__ == "__main__":
    main(sys.argv[1])
