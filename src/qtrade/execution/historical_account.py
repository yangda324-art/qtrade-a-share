"""In-memory historical accounting. Not a broker and never a live execution path.

Dividend tax uses a disclosed conservative 20% reserve, not personal FIFO tax
settlement. Fractional bonus allocation and delisting recovery remain unknown
claims instead of invented cash, shares, or zero-value liquidations.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from decimal import ROUND_DOWN, ROUND_HALF_UP, Decimal
from typing import Any

D = Decimal
ZERO = D(0)
CENT = D("0.01")


def number(value: Any) -> Decimal:
    result = D(str(value))
    if not result.is_finite():
        raise ValueError("non-finite accounting input")
    return result


def historical_fee(day: str, notional: Decimal, side: str) -> Decimal:
    """2020-24 A-share assumption: 3bp commission/min CNY5, dated stamp/transfer."""
    if not "2020-01-01" <= day <= "2024-12-31" or side not in {"buy", "sell"}:
        raise ValueError("unsupported fee period/side")
    notional = number(notional)
    if notional <= 0:
        raise ValueError("invalid notional")
    stamp = D("0.001") if day < "2023-08-28" else D("0.0005")
    transfer = D("0.00002") if day < "2022-04-29" else D("0.00001")
    commission = max(D(5), notional * D("0.0003"))
    return (commission + notional * (transfer + (stamp if side == "sell" else ZERO))).quantize(CENT, rounding=ROUND_HALF_UP)


@dataclass(frozen=True)
class CorporateAction:
    event_id: str
    code: str
    record_date: str
    ex_date: str
    cash_pay_date: str | None
    bonus_listing_date: str | None
    cash: Decimal
    bonus: Decimal
    capitalization: Decimal

    def __post_init__(self) -> None:
        for day in (self.record_date, self.ex_date, self.cash_pay_date, self.bonus_listing_date):
            if day is not None and date.fromisoformat(day).isoformat() != day:
                raise ValueError("invalid action date")
        if not self.event_id or not self.code or self.record_date >= self.ex_date:
            raise ValueError("invalid action identity/timing")
        for field in ("cash", "bonus", "capitalization"):
            value = number(getattr(self, field))
            if value < 0:
                raise ValueError("negative action entitlement")
            object.__setattr__(self, field, value)
        if self.cash and (not self.cash_pay_date or self.cash_pay_date < self.ex_date):
            raise ValueError("missing/invalid cash payment date")
        if self.bonus + self.capitalization and (not self.bonus_listing_date or self.bonus_listing_date < self.ex_date):
            raise ValueError("missing/invalid share listing date")

    @classmethod
    def from_event(cls, event: dict) -> CorporateAction:
        return cls(event["event_id"], event["code"], event["record_date"], event["ex_date"],
                   event["cash_pay_date"], event["bonus_listing_date"],
                   number(event["cash_per_share_before_tax"]), number(event["bonus_per_share"]),
                   number(event["capitalization_per_share"]))


@dataclass
class Lot:
    quantity: int
    acquired: str
    listing: str | None = None

    def available(self, day: str) -> bool:
        return day >= self.listing if self.listing else day > self.acquired


class HistoricalAccount:
    """Record-close entitlements, ex-date receivables, payment-date cash, T+1 lots."""

    def __init__(self, initial_cash: Decimal, actions: list[CorporateAction]) -> None:
        self.cash = number(initial_cash)
        if self.cash <= 0 or len({a.event_id for a in actions}) != len(actions):
            raise ValueError("invalid opening account/duplicate action")
        if len({(a.code, a.ex_date) for a in actions}) != len(actions):
            raise ValueError("duplicate security ex-date")
        self.actions = actions
        self.day = ""
        self.lots: dict[str, list[Lot]] = {}
        self.claims: dict[str, dict] = {}
        self.fractions: list[dict] = []
        self.tax_reserve = ZERO
        self.journal: list[dict] = []
        self.cycles: list[dict] = []
        self.active_cycles: dict[str, int] = {}
        self._closed_day = ""

    def quantity(self, code: str) -> int:
        return sum(lot.quantity for lot in self.lots.get(code, []))

    def available(self, code: str) -> int:
        return sum(lot.quantity for lot in self.lots.get(code, []) if lot.available(self.day))

    @property
    def spendable(self) -> Decimal:
        return max(ZERO, self.cash - self.tax_reserve)

    @property
    def receivables(self) -> Decimal:
        return sum((c["cash"] for c in self.claims.values() if c["issued"] and not c["paid"]), ZERO)

    def _log(self, kind: str, **fields: Any) -> None:
        self.journal.append({"date": self.day, "kind": kind, **fields})

    def begin_day(self, day: str) -> None:
        if date.fromisoformat(day).isoformat() != day or day < self.day:
            raise ValueError("non-monotonic account date")
        if day == self.day:
            return
        if self.day and self._closed_day != self.day:
            raise ValueError("previous session not closed")
        self.day = day
        for claim in self.claims.values():
            action = claim["action"]
            if claim["issued"] or action.ex_date > day:
                continue
            qty = claim["quantity"]
            claim["issued"] = True
            claim["cash"] = (qty * action.cash).quantize(CENT, rounding=ROUND_HALF_UP)
            added = qty * (action.bonus + action.capitalization)
            whole = int(added.to_integral_value(rounding=ROUND_DOWN))
            if whole:
                self.lots.setdefault(action.code, []).append(Lot(whole, day, action.bonus_listing_date))
            if added != whole:
                self.fractions.append({"code": action.code, "event_id": action.event_id,
                                       "fraction": str(added - whole), "status": "registrar_allocation_unknown"})
            # Capitalization assumed from share premium; no personal FIFO tax claim.
            reserve = ((claim["cash"] + qty * action.bonus) * D("0.20")).quantize(CENT, rounding=ROUND_HALF_UP)
            self.tax_reserve += reserve
            cycle = self.cycles[claim["cycle"]]
            cycle["dividends"] += claim["cash"]
            cycle["tax_reserve"] += reserve
            self._log("ex_entitlement", code=action.code, event_id=action.event_id,
                      recorded_quantity=qty, cash_receivable=str(claim["cash"]),
                      whole_shares=whole, fractional_claim=str(added - whole),
                      shares_sellable_from=action.bonus_listing_date, tax_reserve=str(reserve))

    def close_day(self) -> None:
        if not self.day:
            raise ValueError("session not started")
        if self._closed_day == self.day:
            return
        for action in self.actions:
            if action.record_date != self.day or action.event_id in self.claims:
                continue
            qty = self.quantity(action.code)
            if qty:
                self.claims[action.event_id] = {"action": action, "quantity": qty,
                                                "cycle": self.active_cycles[action.code],
                                                "issued": False, "paid": False, "cash": ZERO}
                self._log("record_entitlement", code=action.code, event_id=action.event_id, quantity=qty)
        for claim in self.claims.values():
            action = claim["action"]
            if claim["issued"] and not claim["paid"] and action.cash_pay_date and action.cash_pay_date <= self.day:
                self.cash += claim["cash"]
                claim["paid"] = True
                self._log("dividend_paid", code=action.code, event_id=action.event_id, cash=str(claim["cash"]))
        self._closed_day = self.day

    def trade(self, code: str, side: str, quantity: int, price: Decimal) -> None:
        """Book an already checked historical fill; enforce cash and sellable inventory again."""
        if not self.day or self._closed_day == self.day:
            raise ValueError("trade outside active historical session")
        price = number(price)
        if type(quantity) is not int or quantity <= 0 or price <= 0 or side not in {"buy", "sell"}:
            raise ValueError("invalid fill")
        value = price * quantity
        fee = historical_fee(self.day, value, side)
        if side == "buy":
            if value + fee > self.spendable:
                raise ValueError("insufficient spendable cash")
            if code not in self.active_cycles:
                self.active_cycles[code] = len(self.cycles)
                self.cycles.append({"code": code, "opened": self.day, "closed": None,
                                    "buys": ZERO, "sells": ZERO, "dividends": ZERO, "tax_reserve": ZERO})
            self.cash -= value + fee
            self.lots.setdefault(code, []).append(Lot(quantity, self.day))
            self.cycles[self.active_cycles[code]]["buys"] += value + fee
        else:
            if quantity > self.available(code):
                raise ValueError("T+1 or listing lock / insufficient position")
            if self.cash + value - fee < 0:
                raise ValueError("insufficient cash for minimum sale fee")
            remaining = quantity
            for lot in self.lots.get(code, []):
                if lot.available(self.day):
                    used = min(remaining, lot.quantity)
                    lot.quantity -= used
                    remaining -= used
            self.lots[code] = [lot for lot in self.lots[code] if lot.quantity]
            self.cash += value - fee
            cycle = self.cycles[self.active_cycles[code]]
            cycle["sells"] += value - fee
            if (self.quantity(code) == 0 and not any(f["code"] == code for f in self.fractions)
                    and not any(c["action"].code == code and not c["issued"]
                                and c["action"].bonus + c["action"].capitalization > 0
                                for c in self.claims.values())):
                cycle["closed"] = self.day
                del self.active_cycles[code]
        self._log("fill", code=code, side=side, quantity=quantity, price=str(price),
                  notional=str(value), fee=str(fee))

    def valuation(self, rows: dict[str, dict], delistings: dict[str, str]) -> dict:
        market = ZERO
        unknown, indicative = list(self.fractions), []
        positions = []
        for code in sorted(self.lots):
            qty = self.quantity(code)
            if not qty:
                continue
            row = rows.get(code)
            reason = None
            if code in delistings and self.day >= delistings[code]:
                reason = "delisted_recovery_unknown"
            elif row is None:
                reason = "missing_bar_valuation_unknown"
            try:
                price = number(row["close"]) if row is not None else ZERO
            except (ValueError, ArithmeticError):
                price = ZERO
            if price <= 0:
                reason = reason or "invalid_close"
            if reason:
                unknown.append({"code": code, "quantity": qty, "status": reason})
                value = None
            else:
                value = qty * price
                market += value
                if row["vendor_trade_status"] != "1" or row["observed_activity_blocked"]:
                    indicative.append(code)
            positions.append({"code": code, "quantity": qty, "sellable": self.available(code),
                              "value": None if value is None else float(value), "status": reason or "marked"})
        known = self.cash + self.receivables + market - self.tax_reserve
        return {"date": self.day, "cash": float(self.cash), "spendable": float(self.spendable),
                "receivables": float(self.receivables), "tax_reserve": float(self.tax_reserve),
                "market_value": float(market), "known_net_assets": float(known),
                "net_assets": None if unknown else float(known), "unknown_claims": unknown,
                "indicative_halted_marks": indicative, "positions": positions}

    def completed_pnls(self) -> list[float]:
        return [float(c["sells"] + c["dividends"] - c["buys"] - c["tax_reserve"])
                for c in self.cycles if c["closed"]]
