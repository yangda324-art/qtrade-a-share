"""Cross-security replication checks with no network or research data."""

import json
from decimal import Decimal

import pandas as pd
import pytest

from qtrade.data.research_dividends import FIELDS
from scripts import audit_elastic_transfer as audit
from scripts import collect_elastic_transfer as collect

CODE = "sh.600001"
DAYS = ["2024-05-13", "2024-05-14"]
ENTRY = dict(
    code=CODE,
    ex=DAYS[1],
    record=DAYS[0],
    notice="2024-05-06",
    pay=DAYS[1],
    url="https://example.org/notice",
)
FRAME = pd.DataFrame(dict(session_date=DAYS, preclose=[10, 9.7], close=[10, 9.7]))


def notice(per_ten: float) -> dict:
    return dict(
        SECURITY_CODE=CODE[3:],
        SECUCODE="600001.SH",
        PRETAX_BONUS_RMB=per_ten,
        EX_DIVIDEND_DATE=DAYS[1],
        EQUITY_RECORD_DATE=DAYS[0],
        NOTICE_DATE=ENTRY["notice"],
        BONUS_RATIO=None,
        IT_RATIO=None,
    )


def stub(monkeypatch, cash: str) -> None:
    payment = dict(
        code=CODE,
        dividPlanDate=ENTRY["notice"],
        dividRegistDate=DAYS[0],
        dividOperateDate=DAYS[1],
        dividPayDate=DAYS[1],
        dividCashPsBeforeTax=cash,
    )

    def fake(key):
        year = int(key.split("_")[1])
        rows = [] if year == 2025 else [[payment.get(k, "") for k in FIELDS]]
        return dict(fields=FIELDS, code=CODE, year=year, rows=rows)

    monkeypatch.setattr(audit, "read", fake)


def test_combined_notice_once(monkeypatch) -> None:
    stub(monkeypatch, "0.2")
    rows = [notice(1), notice(2)]
    review = dict(combined=[], missing=[], differential=[])
    with pytest.raises(ValueError, match="notice"):
        audit.reconcile(CODE, FRAME, rows, review, DAYS)
    review["combined"] = [dict(ENTRY, cash=0.3, parts=[1, 2])]
    events = audit.reconcile(CODE, FRAME, rows, review, DAYS)
    assert len(events) == 1 and events[0]["cash_per_share_before_tax"] == 0.3
    assert rows == [notice(1), notice(2)]
    with pytest.raises(ValueError, match="combined"):
        audit.reconcile(CODE, FRAME, [notice(1), notice(3)], review, DAYS)


def test_differential_does_not_change_dividend(monkeypatch) -> None:
    stub(monkeypatch, "0.4")
    review = dict(combined=[], missing=[], differential=[])
    with pytest.raises(ValueError, match="reference price"):
        audit.reconcile(CODE, FRAME, [notice(4)], review, DAYS)
    review["differential"] = [dict(ENTRY, total=100, participating=75)]
    result = audit.reconcile(CODE, FRAME, [notice(4)], review, DAYS)
    assert result[0]["cash_per_share_before_tax"] == 0.4


def test_payment_needs_confirmation(monkeypatch) -> None:
    stub(monkeypatch, "0.3")
    review = dict(combined=[], missing=[], differential=[])
    with pytest.raises(ValueError, match="Unverified"):
        audit.reconcile(CODE, FRAME, [], review, DAYS)
    review["missing"] = [dict(ENTRY, cash=0.3)]
    assert len(audit.reconcile(CODE, FRAME, [], review, DAYS)) == 1


def test_both_sources_missing_requires_explicit_review(monkeypatch) -> None:
    def empty(key):
        return dict(fields=FIELDS, code=CODE, year=int(key.split("_")[1]), rows=[])

    monkeypatch.setattr(audit, "read", empty)
    item = dict(ENTRY, cash=0.3)
    review = dict(combined=[], missing=[item], differential=[])
    with pytest.raises(ValueError, match="two-source"):
        audit.reconcile(CODE, FRAME, [], review, DAYS)
    item["both_missing"] = True
    assert audit.reconcile(CODE, FRAME, [], review, DAYS)[0]["cash_per_share_before_tax"] == 0.3


def test_same_day_duplicate_must_be_verified(monkeypatch) -> None:
    stub(monkeypatch, "0.3")
    original = audit.read
    extra = {"dividPlanDate": ""}

    def dup(key):
        record = original(key)
        if record["rows"]:
            r = dict(zip(FIELDS, record["rows"][0], strict=True)) | extra
            record["rows"].insert(0, [r[k] for k in FIELDS])
        return record

    monkeypatch.setattr(audit, "read", dup)
    proof = (dict(ENTRY, cash="0.3"),)
    with pytest.raises(ValueError, match="duplicate"):
        audit.raw_events(CODE, [])
    _, paid = audit.raw_events(CODE, [], proof)
    assert len(paid) == 1 and paid[DAYS[1]]["dividPlanDate"] == ENTRY["notice"]
    extra["dividCashPsBeforeTax"] = "0.31"
    with pytest.raises(ValueError, match="duplicate"):
        audit.raw_events(CODE, [], proof)


def test_dividend_rounding_must_match_original_cash() -> None:
    from scripts.finish_elastic_transfer import rounding

    assert rounding(4000, 0.200207, "800.83") == Decimal("0.002")
    assert rounding(9000, 0.200207, "1801.86") == Decimal("-0.003")
    assert rounding(100, 0.00005, "0.01") == Decimal("0.005")
    with pytest.raises(ValueError, match="Dividend amount"):
        rounding(4000, 0.200207, "800.82")


def test_archive_and_roster_pins(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(collect, "OUT", tmp_path)
    collect.save("fixture", json.dumps({"answer": 1}).encode())
    assert collect.read("fixture") == {"answer": 1}
    with pytest.raises(FileExistsError):
        collect.save("fixture", b"{}")
    with (tmp_path / "raw/fixture.json.gz").open("ab") as f:
        f.write(b"X")
    with pytest.raises(ValueError, match="Fingerprint"):
        collect.read("fixture")
    with (tmp_path / "protocol.json").open("x") as f:
        json.dump({}, f)
    with pytest.raises(ValueError, match="Fingerprint"):
        collect.inventory()
