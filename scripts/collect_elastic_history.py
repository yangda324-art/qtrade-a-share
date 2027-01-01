"""Serial 2022-23 supplement, separately archived from the original experiment."""

from __future__ import annotations

import gzip
import json
import signal
import sys
import time
from datetime import date, datetime, timezone
from hashlib import sha256
from pathlib import Path

from qtrade.data.research_elastic_history import START, actions, stream
from qtrade.data.research_snapshot import research_sessions
from scripts import collect_elastic_transfer as old

OUT = old.OUT.parent / "ashare_elastic_transfer_history_v1"
RAW = OUT / "raw"
CAL = "87ec46ead1d272bdef510aa9117ef7a37d42eb714952fc295253edee3b576e9b"


def days() -> list[str]:
    calendar = json.loads(
        old.checked(old.ROOT / "research/short_term_reversal_v2/exchange_calendar.json", CAL)
    )
    return (
        research_sessions(calendar, start=date.fromisoformat(START), end=date(2024, 12, 31))
        .strftime("%Y-%m-%d")
        .tolist()
    )


def save(key: str, obj: dict) -> None:
    stored = dict(
        key=key, cohort=old.ROSTER, fetched_at=datetime.now(timezone.utc).isoformat(), **obj
    )
    blob = gzip.compress(json.dumps(stored).encode(), mtime=0)
    with (RAW / (key + ".json.gz")).open("xb") as f:
        f.write(blob)
    with (RAW / (key + ".sha256")).open("x") as f:
        f.write(sha256(blob).hexdigest())


def read(key: str) -> dict:
    digest = (RAW / (key + ".sha256")).read_text()
    obj = json.loads(gzip.decompress(old.checked(RAW / (key + ".json.gz"), digest)))
    if obj["key"] != key or obj["cohort"] != old.ROSTER:
        raise ValueError("Archive identity")
    return obj


def pending(key: str) -> bool:
    if not (RAW / (key + ".json.gz")).exists():
        return True
    read(key)
    return False


def group(sdk: Path, i: int, names: list[str]) -> None:
    jobs = {}
    for c in names:
        if c == "sh.600069":
            continue  # Delisted in 2020; preserved on roster.
        miss = {
            k
            for k in ["bars", "2022", "2023"]
            if pending((k if k == "bars" else "div_" + k) + "_" + c)
        }
        if miss:
            jobs[c] = miss
    key = f"actions_{i:02}"
    if pending(key):
        save(key, actions(names))
    if jobs:
        for k, v in stream(sdk, jobs):
            save(k, v | dict(source="baostock-0.9.4"))


def main() -> None:
    _, _, groups = old.inventory()
    mode, sdk = sys.argv[1:]
    RAW.mkdir(parents=True, exist_ok=True)
    if mode == "pilot":
        indices = [0]
    elif mode == "batch":
        from scripts.audit_elastic_history import pilot

        if pilot() != json.loads((OUT / "pilot.json").read_text()):
            raise ValueError("Pilot changed")
        indices = range(1, len(groups))
    else:
        raise ValueError("Unknown mode")
    signal.signal(signal.SIGALRM, old.timeout)
    failures = []
    for i in indices:
        for attempt in range(2):
            try:
                signal.alarm(110)
                group(Path(sdk), i, groups[i])
                print("archived", i, len(groups[i]), flush=True)
                break
            except (OSError, ValueError) as e:
                print(i, str(e)[:155], flush=True)
                if attempt:
                    failures.append(i)
                    if i == 0 or len(failures) >= 3:
                        raise
                else:
                    time.sleep(2)
            finally:
                signal.alarm(0)
    if failures:
        raise ValueError(f"Incomplete: {failures}")


if __name__ == "__main__":
    main()
