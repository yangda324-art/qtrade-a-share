"""Reconcile saved train ledgers without reading a price or running any strategy."""

import gzip
import json
import sys
from collections import defaultdict
from decimal import Decimal as D
from hashlib import sha256
from pathlib import Path


def audit(directory: Path) -> dict:
    summary = json.loads((directory / "train.json").read_text())
    output = {}
    for name, arm in summary["arms"].items():
        blob = (directory / f"train_{name}.json.gz").read_bytes()
        if sha256(blob).hexdigest() != summary["sha256"][name]:
            raise ValueError("Changed ledger")
        data = json.loads(gzip.decompress(blob))
        account = arm["account"]
        events = defaultdict(list)
        for e in data["journal"]:
            events[e["date"]].append(e)
        shares = defaultdict(int)
        opened = {}
        duration = []
        pnl = defaultdict(D)
        cash = D(3500000)
        paid = reserve = rights = buy = turn = D(0)
        for i, day in enumerate(data["marks"]):
            for e in events[day["date"]]:
                k, c = e["kind"], e["code"]
                if k == "fill":
                    n = D(e["notional"])
                    fee = sum(map(D, e["costs"].values()))
                    if n != D(e["price"]) * e["quantity"] or fee != D(e["fee"]):
                        raise ValueError("Bad transaction")
                    if e["side"] == "buy":
                        if not shares[c]:
                            opened[c] = i
                        shares[c] += e["quantity"]
                        value = -n - fee
                        buy += n
                    else:
                        if i <= opened[c] or shares[c] < e["quantity"]:
                            raise ValueError("Impossible disposal")
                        shares[c] -= e["quantity"]
                        if not shares[c]:
                            duration.append(i - opened.pop(c))
                        value = n - fee
                    cash += value
                    pnl[c] += value
                elif k == "record_entitlement":
                    if shares[c] != e["quantity"]:
                        raise ValueError("Incorrect record-date quantity")
                elif k == "ex_entitlement":
                    shares[c] += e["whole_shares"]
                    rights += D(e["cash_receivable"])
                    reserve += D(e["tax_reserve"])
                    pnl[c] += D(e["cash_receivable"]) - D(e["tax_reserve"])
                elif k == "dividend_paid":
                    paid += D(e["cash"])
                    cash += D(e["cash"])
                else:
                    raise ValueError("Unknown journal row")
            if (
                cash != D(str(day["cash"]))
                or rights - paid != D(str(day["receivables"]))
                or reserve != D(str(day["tax_reserve"]))
                or cash + rights - paid - reserve + D(str(day["market_value"]))
                != D(str(day["net_assets"]))
            ):
                raise ValueError("Daily entitlement or NAV mismatch")
            if day["date"] == "2021-12-31":
                turn = D(str(day["net_assets"]))
        net = cash - reserve - D(3500000)
        if (
            any(shares.values())
            or paid != rights
            or sum(pnl.values()) != net
            or abs(float(net) - account["net"]) > 1e-6
            or len(duration) != account["cycles"]
        ):
            raise ValueError("Unreconciled ending")
        best = max(pnl, key=pnl.get)
        output[name] = {
            "buy": float(buy),
            "hold": sum(duration) / len(duration),
            "first": float(turn / D(3500000) - 1),
            "second": float((cash - reserve) / turn - 1),
            "best": best,
            "pnl": float(pnl[best]),
            "without": float(net - pnl[best]),
            "days": len(data["marks"]),
            "paid": float(paid),
        }
    return output


if __name__ == "__main__":
    print(json.dumps(audit(Path(sys.argv[1])), indent=2))
