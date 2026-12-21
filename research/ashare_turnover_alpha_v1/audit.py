"""Post-hoc ledger attribution. Only reads a completed research directory."""

from __future__ import annotations

import gzip
import json
from collections import Counter
from decimal import Decimal as D
from hashlib import sha256
from math import isclose, sqrt
from pathlib import Path
from statistics import mean, stdev


def inspect_year(folder: Path, year: str, result: dict) -> dict:
    delta = Counter()
    names = {}
    example = {}
    for model, sign in (("base", -1), ("interaction", 1)):
        key = year + "_" + model
        blob = (folder / f"{key}.json.gz").read_bytes()
        if sha256(blob).hexdigest() != result["sha256"][key]:
            raise ValueError("Ledger digest mismatch")
        ledger = json.loads(gzip.decompress(blob))["ledger"]
        stats = result["accounts"][year][model]
        positions = stats["audit"]["concentration"]["by_symbol"]
        names[model] = {k: D(str(v)) for k, v in positions.items()}
        initial = peak = prev = D("3500000")
        dd = D(0)
        returns = []
        for mark in ledger["marks"]:
            nav = D(str(mark["net_assets"]))
            delta[mark["date"]] += sign * (nav - prev)
            returns.append(float(nav / prev - 1))
            peak = max(peak, nav)
            dd = max(dd, 1 - nav / peak)
            prev = nav
        if (
            not isclose(stats["net"], float(prev - initial))
            or not isclose(stats["drawdown"], float(dd))
            or not isclose(stats["sharpe"], sqrt(252) * mean(returns) / stdev(returns))
            or sum(names[model].values()) != prev - initial
        ):
            raise ValueError(f"Unreconciled annual account: {key}")
        if year == "2024":
            code = "sz.000031"
            fills = [
                e
                for e in ledger["journal"]
                if e["kind"] == "fill"
                and e["code"] == code
                and "2024-09-13" <= e["date"] <= "2024-10-08"
            ]
            if [f["side"] for f in fills] != ["buy", "sell"] or fills[0]["quantity"] != fills[1][
                "quantity"
            ]:
                raise ValueError("Unexpected example trade")
            buy, sell = fills
            example[model] = dict(
                rank=ledger["schedule"]["2024-09-12"].index(code) + 1,
                shares=buy["quantity"],
                net=D(sell["notional"]) - D(buy["notional"]) - D(buy["fee"]) - D(sell["fee"]),
            )
    a, b = names["base"], names["interaction"]
    common = a.keys() & b.keys()
    paired = sum(b[c] - a[c] for c in common)
    difference = sum(b.values()) - sum(a.values())
    if sum(delta.values()) != difference:
        raise ValueError("Unmatched daily differences")
    return dict(
        difference=difference,
        traded_by_both=len(common),
        common_contribution=paired,
        exclusive_contribution=difference - paired,
        best_days=delta.most_common(2),
        example=example,
    )


if __name__ == "__main__":
    import sys

    folder = Path(sys.argv[1])
    result = json.loads((folder / "summary.json").read_bytes())
    for year in ("2023", "2024"):
        print(year, json.dumps(inspect_year(folder, year, result), default=str))
