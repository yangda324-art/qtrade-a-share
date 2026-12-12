"""Explicit, non-destructive resolutions of archived research event evidence."""
from __future__ import annotations

import copy
import json
from decimal import Decimal

from qtrade.data.research_actions import MAX_BYTES
from qtrade.data.research_dividends import FIELDS, YEARS, read_dividends


def canonical_dividends(raw: bytes, code: str) -> tuple[list[dict], list[dict]]:
    """Merge only complementary duplicates; never sum or select conflicting values."""
    if len(raw) > MAX_BYTES:
        raise ValueError("response too large")
    payload = json.loads(raw)
    if (payload["code"] != code or payload["kind"] != "dividends_by_operation_year"
            or [y["year"] for y in payload["years"]] != list(YEARS)):
        raise ValueError("dividend identity/coverage mismatch")
    resolutions = []
    for year in payload["years"]:
        if year["fields"] != FIELDS or len(year["rows"]) > 20:
            raise ValueError("dividend schema/row budget mismatch")
        groups: dict[str, list[dict]] = {}
        for values in year["rows"]:
            if len(values) != len(FIELDS) or any(not isinstance(v, str) for v in values):
                raise ValueError("invalid dividend row")
            row = dict(zip(FIELDS, values, strict=True))
            if row["code"] != code or row["dividOperateDate"][:4] != str(year["year"]):
                raise ValueError("dividend code/year mismatch")
            groups.setdefault(row["dividOperateDate"], []).append(row)
        year["rows"] = []
        for day, versions in sorted(groups.items()):
            merged, changes = {}, {}
            for field in FIELDS:
                values = sorted({v[field] for v in versions if v[field] != ""})
                # This field is display prose, not a financial or timing input.
                if len(values) > 1 and field != "dividCashStock":
                    raise ValueError(f"conflicting duplicate: {code} {day} {field}")
                merged[field] = values[0] if values else ""
                if len({v[field] for v in versions}) > 1:
                    changes[field] = {"original": [v[field] for v in versions],
                                      "canonical": merged[field]}
            year["rows"].append([merged[f] for f in FIELDS])
            if len(versions) > 1:
                resolutions.append({"code": code, "date": day, "rows": len(versions),
                                    "policy": "complementary_fields_not_summed",
                                    "changes": changes, "raw_changed": False})
    return read_dividends(json.dumps(payload).encode(), code), resolutions


def reference_terms(notices: list[dict]) -> list[dict]:
    """Calculate explicitly declared share-count derivations, not price fitting."""
    result = copy.deepcopy(notices)
    for item in result:
        if "eligible_shares" in item:
            eligible, total = item["eligible_shares"], item["total_shares"]
            if not isinstance(eligible, int) or not isinstance(total, int) or not 0 < eligible <= total:
                raise ValueError("invalid reference share counts")
            ratio = Decimal(eligible) / Decimal(total)
            cash = Decimal(str(item.get("reference_entitlement_cash", item["actual_cash_per_share_before_tax"])))
            shares = Decimal(str(item["actual_share_multiplier"])) - 1
            item["reference_cash_per_share"] = float(cash * ratio)
            item["reference_share_multiplier"] = float(1 + shares * ratio)
            item["derivation"] = "cash*eligible/total; 1+(multiplier-1)*eligible/total"
    return result
