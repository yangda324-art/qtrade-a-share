"""Parse only the authorized rows in a hash-pinned, single-line ETF archive."""

from __future__ import annotations

import gzip
import io
import json
import re
from hashlib import sha256
from pathlib import Path

from qtrade.data.research_etf_minutes import BAR_ENDS, FIELDS, SHANGHAI


def read_sessions_prefix(path: Path, entry: dict, sessions: int) -> list[list[str]]:
    """Verify the complete blob, but never decode a JSON row after the cutoff."""
    count = sessions * len(BAR_ENDS)
    if not 0 < count <= entry["bars"]:
        raise ValueError("Invalid ETF prefix length")
    blob = path.read_bytes()
    if len(blob) != entry["bytes"] or sha256(blob).hexdigest() != entry["sha256"]:
        raise ValueError("ETF archive hash mismatch")
    decoder = json.JSONDecoder()
    rows = []
    with gzip.open(io.BytesIO(blob), "rt", encoding="utf-8") as stream:
        # Both frozen vendor layouts put the metadata before the rows array.
        buf = stream.read(4096)
        marker = re.search(r',\s*"rows"\s*:\s*\[', buf)
        if not marker:
            raise ValueError("Missing ETF row array")
        meta = json.loads(buf[: marker.start()] + "}")
        if (
            meta["schema"] != "baostock_etf_5min_bars_v1"
            or meta["symbol"] != entry["symbol"]
            or meta["provider"] != "BaoStock"
            or meta["frequency"] != "5min"
            or meta["adjustflag"] != "3"
            or meta["market_timezone"] != SHANGHAI.key
            or tuple(meta["fields"]) != FIELDS
        ):
            raise ValueError("Invalid ETF archive metadata")
        pos = marker.end()
        for i in range(count):
            # The fixed schema has ten short string fields per row. Keep enough
            # lookahead for a row crossing a buffer boundary, not the whole array.
            if len(buf) - pos < 1024:
                buf = buf[pos:] + stream.read(8192)
                pos = 0
            if i:
                if buf[pos : pos + 1] != ",":
                    raise ValueError("Truncated ETF archive")
                pos += 1
            while pos < len(buf) and buf[pos].isspace():
                pos += 1
            row, pos = decoder.raw_decode(buf, pos)
            rows.append(row)
    return rows
