"""Read-only end-mark diagnostics, never an alternate validation decision."""

import gzip
import json
import math
import sys
from collections import defaultdict
from decimal import Decimal as D
from hashlib import sha256
from pathlib import Path
from statistics import mean, median, stdev


def mark(path: Path, digest: str) -> dict:
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != digest:
        raise ValueError("Ledger changed")
    data = json.loads(gzip.decompress(raw))
    marks = data["marks"]
    if len(marks) != 242 or marks[-1]["date"] != "2023-12-29":
        raise ValueError("Not a complete 2023 valuation path")
    events = defaultdict(list)
    for e in data["journal"]:
        events[e["date"]].append(e)
    shares, basis, opened = defaultdict(int), defaultdict(D), {}
    charges = defaultdict(D)
    cash = D(3500000)
    nav = [float(cash)]
    exposure, completed, bought_days = [], [], set()
    rights = reserve = turnover = bought = paid = D(0)
    for i, day in enumerate(marks):
        for e in events[day["date"]]:
            c = e["code"]
            if e["kind"] == "fill":
                qty, value = e["quantity"], D(e["notional"])
                fee = sum(map(D, e["costs"].values()))
                if fee != D(e["fee"]) or qty * D(e["price"]) != value:
                    raise ValueError("Fill mismatch")
                for k, x in e["costs"].items():
                    charges[k] += D(x)
                turnover += value
                if e["side"] == "buy":
                    if shares[c]:
                        raise ValueError("Unexpected second entry")
                    opened[c] = i
                    shares[c] += qty
                    bought_days.add(i)
                    bought += value
                    change = -value - fee
                else:
                    if shares[c] < qty or i <= opened[c]:
                        raise ValueError("Invalid inventory")
                    shares[c] -= qty
                    change = value - fee
                basis[c] += change
                cash += change
                if shares[c] == 0:
                    completed.append(basis.pop(c))
                    del opened[c]
            elif e["kind"] == "record_entitlement":
                if shares[c] != e["quantity"]:
                    raise ValueError("Record date mismatch")
            elif e["kind"] == "ex_entitlement":
                shares[c] += e["whole_shares"]
                rights += D(e["cash_receivable"])
                reserve += D(e["tax_reserve"])
                basis[c] += D(e["cash_receivable"]) - D(e["tax_reserve"])
            elif e["kind"] == "dividend_paid":
                paid += D(e["cash"])
                cash += D(e["cash"])
            else:
                raise ValueError("Unknown ledger entry")
        mv = D(str(day["market_value"]))
        net = cash + rights - paid + mv - reserve
        if (
            cash != D(str(day["cash"]))
            or rights - paid != D(str(day["receivables"]))
            or reserve != D(str(day["tax_reserve"]))
            or net != D(str(day["net_assets"]))
        ):
            raise ValueError("Account mismatch")
        nav.append(float(net))
        exposure.append(float(mv / net))
    if net - D(3500000) != sum(completed) + sum(basis.values()) + mv:
        raise ValueError("Mark attribution mismatch")
    returns = [v / u - 1 for u, v in zip(nav[:-1], nav[1:], strict=True)]
    scale = math.sqrt(252)
    downside = math.sqrt(mean(min(x, 0) ** 2 for x in returns))
    return {
        "net": float(net - 3500000),
        "return": float(net / 3500000 - 1),
        "shares": {k: v for k, v in shares.items() if v},
        "market_value": float(mv),
        "closed_net": float(sum(completed)),
        "open_mark_net": float(sum(basis.values()) + mv),
        "drawdown": max(1 - x / max(nav[: i + 1]) for i, x in enumerate(nav)),
        "sharpe": scale * mean(returns) / stdev(returns),
        "vol": scale * stdev(returns),
        "sortino": scale * mean(returns) / downside if downside else None,
        "exposure": mean(exposure),
        "turnover": float(turnover / 3500000),
        "costs": {k: float(v) for k, v in charges.items()},
        "reserve": float(reserve),
        "events_paid": float(paid),
        "cycles": len(completed),
        "buy_days": len(bought_days),
        "closed_win": mean(v > 0 for v in completed),
        "unit": float((net - 3500000) * 10000 / bought),
        "last_attempts": [
            x for x in data["attempts"] if x["date"] == marks[-1]["date"] and x["pending"]
        ],
    }


def audit(out: Path) -> dict:
    record = json.loads((out / "validation.json").read_text())
    report = {}
    for name, arm in record["arms"].items():
        main = mark(out / f"validation_{name}.json.gz", record["sha256"][name])
        if name != "baseline":
            controls = [
                mark(out / f"validation_{name}_control_{x['draw']:02}.json.gz", x["ledger_sha256"])
                for x in arm["controls"]
            ]
            if len(controls) != 20:
                raise ValueError("Missing control")
            main["comparable_marks"] = {
                "median_return": median(c["return"] for c in controls),
                "median_turnover": median(c["turnover"] for c in controls),
                "median_exposure": median(c["exposure"] for c in controls),
                "wins": sum(c["return"] < main["return"] for c in controls),
                "median_scaled_gap": median(
                    min(c["exposure"], main["exposure"])
                    * (main["return"] / main["exposure"] - c["return"] / c["exposure"])
                    for c in controls
                ),
            }
        report[name] = main
    return report


if __name__ == "__main__":
    print(json.dumps(audit(Path(sys.argv[1])), indent=2, allow_nan=False))
