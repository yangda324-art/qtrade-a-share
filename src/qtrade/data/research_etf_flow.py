"""Amount-preserving view of the pinned, unadjusted historical ETF archive."""

from __future__ import annotations

import gzip
import json
from dataclasses import dataclass
from datetime import date, datetime
from decimal import Decimal
from hashlib import sha256
from pathlib import Path

from qtrade.data.research_etf_minutes import BAR_ENDS, FIELDS, SHANGHAI, EtfBar


@dataclass(frozen=True)
class FlowBar(EtfBar):
    amount: Decimal

    @property
    def vwap(self) -> Decimal | None:
        if self.volume <= 0 or not self.amount.is_finite() or self.amount <= 0:
            return None
        price = self.amount / self.volume
        # The archive audit allows one tick of vendor rounding. Do not silently
        # move an out-of-range average to a more convenient execution price.
        return price if self.low <= price <= self.high else None

    @classmethod
    def from_audited_row(cls, end: datetime, row: list[str]) -> FlowBar:
        if row[1] != end.strftime("%Y%m%d%H%M%S000") or row[9] != "3":
            raise ValueError("Unexpected ETF time or adjustment")
        return cls(end, *map(Decimal, row[3:7]), int(row[7]), Decimal(row[8]))


def read_prefix(path: Path, entry: dict, days: tuple[str, ...]) -> list[list[str]]:
    """Authenticate the whole compressed object, expose only the requested prefix."""
    blob = path.read_bytes()
    if len(blob) != entry["bytes"] or sha256(blob).hexdigest() != entry["sha256"]:
        raise ValueError("ETF archive hash mismatch")
    payload = json.loads(gzip.decompress(blob))
    if (
        payload["symbol"] != entry["symbol"]
        or payload["provider"] != "BaoStock"
        or payload["frequency"] != "5min"
        or payload["adjustflag"] != "3"
        or payload["market_timezone"] != SHANGHAI.key
        or tuple(payload["fields"]) != FIELDS
        or len(payload["rows"]) != entry["bars"]
    ):
        raise ValueError("Invalid ETF archive metadata")
    return payload["rows"][: len(days) * len(BAR_ENDS)]


def build_session(day: str, rows: list[list[str]]) -> tuple[FlowBar, ...]:
    session = date.fromisoformat(day)
    return tuple(
        FlowBar.from_audited_row(datetime.combine(session, clock, SHANGHAI), row)
        for clock, row in zip(BAR_ENDS, rows, strict=True)
    )
