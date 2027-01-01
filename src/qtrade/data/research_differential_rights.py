"""Validate differential distribution quotes separately from shareholder entitlements."""

from __future__ import annotations

from dataclasses import replace
from decimal import ROUND_HALF_UP
from decimal import Decimal as D

from qtrade.data.research_training_panel import Panel


def check_notice(row: dict, terms: dict, before: D, reference: D, previous: str) -> dict:
    cash, transfer, quote_cash, quote_transfer = (
        D(row[k]) for k in ("cash", "transfer", "ref_cash", "ref_transfer")
    )
    total, participating = D(row["total"]), D(row["participating"])
    if not (
        row["notice"] <= row["record"] == previous < row["ex"]
        and 0 < participating < total
        and before > cash >= quote_cash >= 0
        and transfer >= quote_transfer >= 0
        and reference > 0
        and terms
        == dict(record=previous, notice=row["notice"], cash=cash, cap=transfer, bonus=D(0), rows=1)
    ):
        raise ValueError("Announcement or holder terms disagree")
    # Announcements publish rounded/truncated numbers, sometimes per 10 shares.
    for real, quote in [(cash, quote_cash), (transfer, quote_transfer)]:
        if real == 0:
            continue
        unit = D(1).scaleb(quote.as_tuple().exponent)
        if quote <= 0 or abs(real * participating / total - quote) > unit + 1 / total:
            raise ValueError("Participating share count does not support quotation")
    exact = (before - quote_cash) / (1 + quote_transfer)
    old = (before - cash) / (1 + transfer)
    if exact.quantize(D(".01"), rounding=ROUND_HALF_UP) != reference or abs(old - reference) <= D(
        ".011"
    ):
        raise ValueError("Unverified reference price")
    return dict(
        **row,
        previous_close=str(before),
        unadjusted_formula=str(old),
        quoted_formula=str(exact),
        reference=str(reference),
    )


def verified(panel: Panel, events: dict, notices: list[dict]) -> tuple[Panel, list[dict]]:
    flags = panel.anomalies.copy()
    proof = []
    for row in notices:
        code, day = row["code"], row["ex"]
        i, j = panel.codes.index(code), panel.dates.index(day)
        if (
            not flags[i, j]
            or j == 0
            or panel.cash[i, j] != float(row["cash"])
            or panel.multiplier[i, j] != float(1 + D(row["transfer"]))
        ):
            raise ValueError("Not the original flagged distribution: " + code)
        proof.append(
            check_notice(
                row,
                events[code, day],
                D(str(panel.bars[i, j - 1, 3])),
                D(str(panel.bars[i, j, 4])),
                panel.dates[j - 1],
            )
        )
        flags[i, j] = False
    return replace(panel, anomalies=flags), proof
