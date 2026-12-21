"""One serial, pilot-gated collection for the approved 2025 historical comparison."""

from __future__ import annotations

import gzip
import json
import signal
import sys
import time
from datetime import datetime, timezone
from hashlib import sha256
from pathlib import Path

from qtrade.data.research_elastic_holdout import em, em_request, stream

ROOT = Path(__file__).resolve().parents[1]
NAME = "ashare_elastic_holdout_v1"
OUT = ROOT / "data/research" / NAME
PLAN = ROOT / "research" / NAME
PILOT = ["sh.603871", "sz.002271", "sh.688196"]
REQUEST = "2f027d9c693e5c347d864c2274b0b2cc17d65a08d9aabc55c579b5e77cecf695"
ACCEPTED = "d114e42718cd06b3944b1c0f4877a5d434b72fdf376f55e3e8e3d03aa14aaafa"


def checked(path: Path, pin: str) -> bytes:
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != pin:
        raise ValueError(f"Fingerprint mismatch: {path.name}")
    return raw


def inventory() -> tuple[dict, dict, list[str]]:
    request = json.loads(checked(PLAN / "protocol.json", REQUEST))
    checked(PLAN / "PLAN.md", request["plan_sha256"])
    parent = request["parent"]
    lock = json.loads(checked(ROOT / parent["path"], parent["sha256"]))
    pilot = json.loads(checked(OUT / "pilot/accepted.json", ACCEPTED))
    if not pilot["passed"] or pilot["codes"] != PILOT or pilot["request"] != REQUEST:
        raise ValueError("Pilot not accepted")
    for key, pin in pilot["files"].items():
        checked(OUT / "pilot" / key, pin)
    names = []
    for n in (1, 2):
        item = lock["universe"][f"cohort_{n}"]
        codes = sorted(json.loads((ROOT / item["path"]).read_bytes())[item["field"].split(".")[0]])
        if sha256(json.dumps(codes, separators=(",", ":")).encode()).hexdigest() != item["sha256"]:
            raise ValueError("Cohort changed")
        names.extend(codes)
    retired = json.loads(
        (ROOT / "research/short_term_reversal_v2/delisting_review_v1.json").read_bytes()
    )
    excluded = {j["code"] for j in retired["events"] if j["delisting_date"] < "2025-01-01"}
    excluded.update({"sz.002220", "sz.000976", "sh.600891"})
    active = [c for c in names if c not in excluded and c not in PILOT]
    if len(set(names)) != 200 or len(active) != 187 or len(excluded) != 10:
        raise ValueError("Unexpected coverage")
    return request, lock, active


def save(key: str, raw: bytes, **metadata) -> None:
    path = OUT / "raw"
    path.mkdir(parents=True, exist_ok=True)
    data = gzip.compress(raw, mtime=0)
    with (path / (key + ".json.gz")).open("xb") as f:
        f.write(data)
    entry = dict(
        sha256=sha256(data).hexdigest(),
        request=REQUEST,
        archived_at=datetime.now(timezone.utc).isoformat(),
        **metadata,
    )
    with (path / (key + ".json")).open("x") as f:
        json.dump(entry, f, ensure_ascii=False)


def read(key: str) -> dict:
    path = OUT / "raw"
    item = json.loads((path / (key + ".json")).read_bytes())
    if item["request"] != REQUEST:
        raise ValueError("Wrong request")
    return json.loads(gzip.decompress(checked(path / (key + ".json.gz"), item["sha256"])))


def pending(key: str) -> bool:
    if not (OUT / "raw" / (key + ".json")).exists():
        return True
    read(key)
    return False


def _timeout(*args):
    raise TimeoutError("Batch timeout")


def collect(sdk: Path) -> None:
    _, _, names = inventory()
    signal.signal(signal.SIGALRM, _timeout)
    for i in range(0, len(names), 10):
        codes = names[i : i + 10]
        for attempt in range(2):
            todo = [c for c in codes if pending("bars_" + c) or pending("div_" + c)]
            if not todo:
                break
            try:
                signal.alarm(150)
                for key, obj in stream(sdk, todo):
                    if pending(key):
                        save(key, json.dumps(obj).encode(), source="baostock-0.9.4")
                break
            except (TimeoutError, OSError, ValueError) as exc:
                print(i, attempt, str(exc)[:160], flush=True)
                if attempt:
                    raise
                time.sleep(2)
            finally:
                signal.alarm(0)
        for j in range(0, len(codes), 5):
            cs = codes[j : j + 5]
            for k in ("equity", "actions"):
                key = f"{k}_{i + j:03}"
                if not pending(key):
                    continue
                for attempt in range(2):
                    try:
                        raw = em(cs, k)
                        result = json.loads(raw)["result"]
                        if (
                            not result
                            or result["pages"] != 1
                            or result["count"] != len(result["data"])
                        ):
                            raise ValueError(f"Missing or split response: {key}")
                        url, params = em_request(cs, k)
                        save(key, raw, codes=cs, source=url, params=params)
                        time.sleep(0.35)
                        break
                    except (OSError, ValueError, KeyError) as exc:
                        print(key, attempt, str(exc)[:180], flush=True)
                        if attempt:
                            raise
                        time.sleep(2)
        print("Archived", i + len(codes) + len(PILOT), "/190; pending verification", flush=True)


if __name__ == "__main__":
    collect(Path(sys.argv[1]))
