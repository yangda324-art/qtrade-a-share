"""Check the saved training ledger independently; no prices, replays or new tests of signals."""

import gzip
import json
import sys
from collections import defaultdict
from decimal import ROUND_HALF_UP, Decimal
from hashlib import sha256
from pathlib import Path


def audit(path: Path) -> dict:
    report = json.loads((path / "train.json").read_text())
    ledger = path / "train.jsonl.gz"
    if sha256(ledger.read_bytes()).hexdigest() != report["ledger_sha256"]:
        raise ValueError("Ledger changed")
    records = defaultdict(list)
    with gzip.open(ledger, "rt") as stream:
        for row in map(json.loads, stream):
            records[row["arm"]].append(row)
    diagnostic = report["diagnostic"]
    expected = {
        "raw_fixed": {"30": diagnostic["raw_fixed"]},
        "unique_fixed": {"30": diagnostic["unique_fixed"]},
        "selling_climax": {"30": diagnostic["shared_30"], "75": diagnostic["shared_75"]},
        **{
            name: {"30": arm["shadow"], "75": arm["account"]}
            for name, arm in report["arms"].items()
        },
    }
    if records.keys() != expected.keys():
        raise ValueError("Missing arm")
    result = {}
    for name, horizons in expected.items():
        rows = records[name]
        buys = [r for r in rows if "entry" in r]
        if name != "raw_fixed":
            keys = {(r["signal"], r["theme"]) for r in rows}
            if len(keys) != len(rows):
                raise ValueError("Duplicate risk bucket")
        for h, target in horizons.items():
            daily = defaultdict(Decimal)
            returns = []
            for r in buys:
                entry, leg = r["entry"], r[h]
                sold = [s["fill"] for s in leg["sales"] if s["fill"]]
                if entry["quantity"] != sum(f["quantity"] for f in sold):
                    raise ValueError("Position not flat")
                if entry["quantity"] * 100 > r["volume"] or any(
                    s["fill"] and s["fill"]["quantity"] * 100 > 5 * s["bar_volume"]
                    for s in leg["sales"]
                ):
                    raise ValueError("Participation cap breached")
                amounts = [Decimal(f["notional"]) for f in [entry, *sold]]
                fees = sum(
                    max(5, (v / 10000).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP))
                    for v in amounts
                )
                slip = sum(amounts) * Decimal("0.00015")
                gross = sum(amounts[1:]) - amounts[0]
                net = gross - fees - slip
                if (gross, fees, slip, net) != tuple(
                    Decimal(leg[key]) for key in ("gross", "fees", "slippage", "net")
                ):
                    raise ValueError("Slice P&L mismatch")
                daily[r["day"]] += net
                returns.append(gross * 10000 / amounts[0])
            if (
                len(buys) != target["trades"]
                or len(rows) != target["orders"]
                or abs(float(sum(daily.values())) - target["net"]) > 1e-6
                or any(
                    abs(float(daily[d]) - x) > 1e-6
                    for d, x in zip(report["days"], target["daily_pnl"], strict=True)
                )
            ):
                raise ValueError("Account mismatch")
            result[f"{name}_{h}"] = {
                "orders": len(rows),
                "trades": len(buys),
                "reserve_binds": sum(r["requested"] < r["desired"] for r in buys),
                "gross_equal_bp": float(sum(returns) / len(buys)) if buys else None,
                "gross_weighted_bp": target["gross"] * 10000 / target["buy"] if buys else None,
            }
    return result


if __name__ == "__main__":
    print(json.dumps(audit(Path(sys.argv[1])), indent=2))
