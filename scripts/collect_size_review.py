"""Pilot-gated, append-only extension of 92 historical equity histories."""

from __future__ import annotations

import argparse
import csv
import gzip
import io
import json
import time
from datetime import UTC, datetime
from hashlib import sha256

from qtrade.data.research_size_review import EQUITY_URL, PILOT, fetch, params, parse, verify_pilot
from scripts.run_size_portfolios import (
    PINS,
    ROOT,
    SIZE,
    _write_new,
    batches,
    checked,
    inputs,
    read_batch,
    share_events,
)

PLAN = ROOT / "research/size_stagger_2024_v1"
OUT = ROOT / "data/research/size_stagger_2024_v1"
PLAN_HASH = "faf0408af208961a14ce4fd3dfd051610c70bf5bb262da05c3369035144061c3"
LIST_HASH = "6965b27383362958459f1095abd9fbd165fbd09b61be80ab9fe3dccd68639520"
PHASE7 = "6e5639fac1ef36cd671ba20f8dd3aca7d4bd53171cc061769b4a3e055a3a1dd3"


def required() -> dict:
    checked(PLAN / "PLAN.md", PLAN_HASH)
    frozen = json.loads(checked(OUT.parent / "size_stagger_v1/protocol.json", PHASE7))
    for path, digest in frozen["code"].items():
        checked(ROOT / path, digest)
    data = checked(PLAN / "required_equity.csv", LIST_HASH)
    return {r["code"]: r for r in csv.DictReader(io.StringIO(data.decode()))}


def histories(*, collect: bool = False, pilot: bool = False) -> tuple[dict, dict]:
    needs = required()
    other = sorted(set(needs) - set(PILOT))
    groups = [PILOT] + [other[i : i + 5] for i in range(0, len(other), 5)]
    original, dates = inputs()
    previous = {}
    hashes = json.loads(checked(SIZE / "analysis/audit.json", PINS["size_audit"]))["raw_sha256"]
    for i, names in enumerate(batches(original)):
        key = f"shares/batch_{i:02}"
        raw = read_batch(SIZE / key, names, dates, True)
        if sha256(raw).hexdigest() != hashes[key]:
            raise ValueError("Previous archive changed")
        previous.update(share_events(raw, names, dates))
    equity, digests = {}, {}
    for i, codes in enumerate(groups[:1] if pilot else groups):
        folder = OUT / "shares" / f"batch_{i:02}"
        meta = folder / "source.json"
        source = {"url": EQUITY_URL, "params": params(codes), "plan": PLAN_HASH}
        if folder.exists():
            ref = json.loads(meta.read_bytes())
            if any(ref[k] != v for k, v in source.items()):
                raise ValueError("Unexpected batch metadata")
            raw = gzip.decompress(checked(folder / "raw.json.gz", ref["sha256"]))
            part = parse(raw, codes, previous)
        else:
            if not collect or (not i and not pilot):
                raise ValueError("Missing archived batch; complete the pilot first")
            if i:
                time.sleep(1)
            raw = fetch(codes)
            part = parse(raw, codes, previous)
            blob = gzip.compress(raw, mtime=0)
            folder.mkdir(parents=True, exist_ok=False)
            with (folder / "raw.json.gz").open("xb") as f:
                f.write(blob)
            _write_new(
                meta,
                source
                | {"fetched_at": datetime.now(UTC).isoformat(), "sha256": sha256(blob).hexdigest()},
            )
        if not i:
            verify_pilot(part)
        for c in codes:
            equity[c] = part[c]
        digests[folder.name] = sha256(raw).hexdigest()
        if collect:
            print(folder.name, len(equity), "verified", flush=True)
    counts = {c: len(rows) - len(previous[c]) for c, rows in equity.items()}
    return equity, dict(
        raw_sha256=digests, updates=counts, previous=sum(len(previous[c]) for c in equity)
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--pilot", action="store_true")
    mode.add_argument("--remaining", action="store_true")
    shares, audit = histories(collect=True, pilot=parser.parse_args().pilot)
    print(
        "stocks",
        len(shares),
        "overlap",
        audit["previous"],
        "updates",
        sum(audit["updates"].values()),
    )
