"""Offline reconciliation for the disjoint historical sample."""

from __future__ import annotations

import json
from hashlib import sha256

from qtrade.backtest.swing_study import verify
from qtrade.data.research_amihud_size import known_size
from qtrade.data.research_dividends import FIELDS
from qtrade.data.research_elastic_history import OVERLAP
from qtrade.data.research_holdout_inputs import parse_reports
from qtrade.data.research_normalization import normalize_daily
from qtrade.data.research_size_transfer import distribution
from scripts.collect_elastic_history import OUT, RAW, days, old, read


def normalize(bar: dict, code: str, dates: list[str]) -> tuple:
    plan = json.loads((old.ROOT / "research/smc_expansion_v1/cohort.json").read_bytes())[
        "data_protocol"
    ]
    # This split only validates the vendor segment; scoring uses the joined calendar.
    split = min(240, len(dates) - 1)
    current = plan | dict(
        start=dates[0],
        end=dates[-1],
        periods=dict(
            development=[dates[0], dates[split - 1]], validation=[dates[split], dates[-1]]
        ),
    )
    return normalize_daily(bar, code=code, plan=current, sessions=set(dates))


def notices(i: int, codes: list[str]) -> list[dict]:
    page = read(f"actions_{i:02}")["response"]["result"]
    if page["count"] != len(page["data"]) or page["pages"] != 1:
        raise ValueError("Invalid page")
    for r in page["data"]:
        c, side = r["SECUCODE"].split(".")
        if (
            side.lower() + "." + c not in codes
            or c != r["SECURITY_CODE"]
            or r["EX_DIVIDEND_DATE"][:4] not in ("2022", "2023")
        ):
            raise ValueError("Wrong issuer or ex date")
    return page["data"]


def payments(c: str) -> dict:
    result = {}
    for year in (2022, 2023):
        pay = read(f"div_{year}_{c}")
        if pay["code"] != c or pay["fields"] != FIELDS or pay["year"] != year:
            raise ValueError("Wrong payment input")
        for row in pay["rows"]:
            p = dict(zip(FIELDS, row, strict=True))
            d = p["dividOperateDate"]
            if p["code"] != c or d[:4] != str(year) or d in result:
                raise ValueError(f"Wrong payment {c} {d}")
            result[d] = p
    return result


def pilot() -> dict:
    _, _, groups = old.inventory()
    codes = groups[0]
    clock = days()
    feed = clock[: clock.index(OVERLAP) + 1]
    eq = parse_reports(old.read("equity_00"), codes, equity=True)
    actions = notices(0, codes)
    checks = {}
    for c in codes:
        bars = read("bars_" + c)
        frame, report = normalize(bars, c, feed)
        if (
            report["quality_issues"]
            or report["missing_sessions"]
            or bars["rows"][-1] != old.read("bars_" + c)["rows"][0]
        ):
            raise ValueError("Gap or discrepant overlapping bar")
        paid = payments(c)
        rows = [r for r in actions if r["SECURITY_CODE"] == c[3:]]
        if sorted(r["EX_DIVIDEND_DATE"][:10] for r in rows) != sorted(paid):
            raise ValueError("Unmatched notice")
        active = verify([distribution(c, r, paid[r["EX_DIVIDEND_DATE"][:10]]) for r in rows], feed)
        last = None
        for r in frame.itertuples():
            if (
                not r.observed_activity_blocked
                and not r.low - 0.001 <= r.amount / r.volume <= r.high + 0.001
            ):
                raise ValueError("Volume unit")
            event = active.get((c, r.session_date), {})
            if (
                last
                and abs(
                    (last - event.get("cash_per_share_before_tax", 0))
                    / event.get("share_multiplier", 1)
                    - r.preclose
                )
                > 0.00500001
            ):
                raise ValueError(f"Price mismatch {c} {r.session_date}")
            last = r.close
        for idx in [240, 482]:
            for d in clock[idx : idx + 221 : 10]:
                if known_size(eq[c], d, 1)["status"] != "ok":
                    raise ValueError("Missing point-in-time shares")
        checks[c] = dict(rows=len(frame), events=len(active), share_dates=46, overlap=True)
    keys = ["actions_00"] + [k + c for c in codes for k in ["bars_", "div_2022_", "div_2023_"]]
    return dict(
        codes=checks,
        files={k: sha256((RAW / (k + ".json.gz")).read_bytes()).hexdigest() for k in keys},
    )


if __name__ == "__main__":
    result = pilot()
    print(result["codes"])
    with (OUT / "pilot.json").open("x") as fp:
        json.dump(result, fp, indent=2)
