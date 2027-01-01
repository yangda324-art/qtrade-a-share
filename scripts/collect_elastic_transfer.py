"""Price-blind, gated serial collection. No overwrites; offline revalidation on reuse."""

from __future__ import annotations

import csv
import gzip
import json
import signal
import sys
import time
from datetime import datetime, timezone
from hashlib import sha256
from pathlib import Path

from qtrade.data.research_elastic_holdout import em, em_request
from qtrade.data.research_elastic_transfer import stream
from scripts.collect_elastic_holdout import ROOT, checked

OUT = ROOT / "data/research/ashare_elastic_transfer_v1"
PIN = "f9a985009c3ad1da8394db9bceecec082b3541eaea2f6e16f33ac42ce4737a31"
ROSTER = "1aefe6cdaaf6557561d13ec391f1232a16fa68833d4f2a89f4bf8e1f02b372c0"


def inventory() -> tuple[dict, dict, list[list[str]]]:
    plan = json.loads(checked(OUT / "protocol.json", PIN))
    parent = plan["model_rules"]
    lock = json.loads(checked(ROOT / parent["path"], parent["sha256"]))
    checked(ROOT / lock["source_model"]["path"], lock["source_model"]["sha256"])
    rows = list(csv.DictReader(checked(OUT / "cohort.csv", ROSTER).decode().splitlines()))
    names = [r["code"] for r in rows]
    old = []
    for n in (1, 2):
        ref = lock["universe"][f"cohort_{n}"]
        old.extend(json.loads((ROOT / ref["path"]).read_bytes())[ref["field"].split(".")[0]])
    for group, key in [(names, "new_cohort_sha256"), (old, "excluded_sha256")]:
        signature = sha256(json.dumps(sorted(group), separators=(",", ":")).encode()).hexdigest()
        if len(set(group)) != 200 or signature != plan[key]:
            raise ValueError("Changed roster")
    if set(names) & set(old):
        raise ValueError("Cohort overlap")
    pilot = plan["proposed_pilot"]
    rest = [c for c in names if c not in pilot]
    return plan, lock, [pilot] + [rest[i : i + 5] for i in range(0, len(rest), 5)]


def read(key: str) -> dict:
    prefix = OUT / "raw" / key
    meta = json.loads(Path(str(prefix) + ".json").read_bytes())
    if meta["request"] != PIN or meta["key"] != key:
        raise ValueError("Archive identity")
    return json.loads(gzip.decompress(checked(Path(str(prefix) + ".json.gz"), meta["sha256"])))


def pending(key: str) -> bool:
    if not (OUT / "raw" / (key + ".json")).exists():
        return True
    read(key)
    return False


def save(key: str, raw: bytes, **metadata) -> None:
    folder = OUT / "raw"
    folder.mkdir(exist_ok=True)
    blob = gzip.compress(raw, mtime=0)
    with (folder / (key + ".json.gz")).open("xb") as f:
        f.write(blob)
    meta = dict(
        sha256=sha256(blob).hexdigest(),
        request=PIN,
        key=key,
        at=datetime.now(timezone.utc).isoformat(),
        **metadata,
    )
    with (folder / (key + ".json")).open("x") as f:
        json.dump(meta, f, ensure_ascii=False)


def group(sdk: Path, n: int, codes: list[str]) -> None:
    def missing(c):
        if pending("bars_" + c):
            return True
        return bool(read("bars_" + c)["rows"]) and any(
            pending(f"div_{y}_{c}") for y in (2024, 2025)
        )

    todo = [c for c in codes if missing(c)]
    if todo:
        for key, row in stream(sdk, todo):
            if pending(key):
                save(key, json.dumps(row).encode(), source="baostock-0.9.4")
    for category in ("equity", "actions"):
        key = f"{category}_{n:02}"
        if not pending(key):
            continue
        raw = em(codes, category)
        obj = json.loads(raw)
        r = obj.get("result")
        if not r or r["pages"] != 1 or r["count"] != len(r["data"]):
            raise ValueError(f"Invalid page {key}: {str(obj)[:100]}")
        url, params = em_request(codes, category)
        save(key, raw, codes=codes, source=url, params=params)
        time.sleep(0.35)


def timeout(*args):
    raise TimeoutError("Batch timeout")


def collect(sdk: Path, mode: str) -> None:
    _, _, groups = inventory()
    if mode == "pilot":
        work = [0]
    elif mode == "batch":
        from scripts.audit_elastic_transfer import verify_pilot

        verify_pilot()
        work = range(1, len(groups))
    else:
        raise ValueError("pilot or batch")
    signal.signal(signal.SIGALRM, timeout)
    for n in work:
        for attempt in range(2):
            try:
                signal.alarm(120)
                group(sdk, n, groups[n])
                break
            except (ValueError, OSError) as err:
                print(n, attempt, str(err)[:160], flush=True)
                if attempt:
                    raise
                time.sleep(2)
            finally:
                signal.alarm(0)
        print("Archived", sum(map(len, groups[: n + 1])), "/200", flush=True)


if __name__ == "__main__":
    collect(Path(sys.argv[2]), sys.argv[1])
