from __future__ import annotations

import pandas as pd
import pytest

from qtrade.data.research_cohort import sha256
from qtrade.data.research_expansion_review import review_halted_rows, verify_notice


def bar(volume):
    return pd.DataFrame([{"session_date": "2020-01-15", "vendor_code": "sz.002645",
                          "vendor_trade_status": "0", "observed_activity_blocked": True,
                          "volume": volume, "amount": volume, "open": 10, "high": 10,
                          "low": 10, "close": 10, "preclose": 10}])


def notice():
    return {"code": "sz.002645", "dates": ["2020-01-15"], "file": "notice.pdf"}


@pytest.mark.parametrize("volume", [None, 0, 100])
def test_every_halt_needs_notice_and_cannot_execute(volume):
    frame = bar(volume)
    original = frame.copy(deep=True)
    assert review_halted_rows(frame, code="sz.002645", notices=[])["blockers"]
    review = review_halted_rows(frame, code="sz.002645", notices=[notice()])
    assert not review["blockers"]
    decision = review["details"][0]["execution_check"]
    assert not decision["market_data_eligible"]
    assert decision["quantity"] == 100 and decision["cash_change"] == 0
    assert review["details"][0]["unknown_volume_or_amount"] == (volume is None)
    pd.testing.assert_frame_equal(frame, original)


@pytest.mark.parametrize("fault", ["duplicate", "wrong_date", "wrong_code", "unblocked"])
def test_notice_and_halt_mismatch_fails_closed(fault):
    frame, evidence = bar(None), [notice()]
    if fault == "duplicate":
        evidence.append(notice())
    elif fault == "wrong_date":
        evidence[0]["dates"] = ["2020-01-16"]
    elif fault == "wrong_code":
        evidence[0]["code"] = "sz.002124"
    else:
        frame.loc[0, "observed_activity_blocked"] = False
    assert review_halted_rows(frame, code="sz.002645", notices=evidence)["blockers"]


def test_notice_hash_and_local_path_must_match(tmp_path):
    raw = b"%PDF synthetic test fixture, not evidence"
    p = tmp_path / "notice.pdf"
    p.write_bytes(raw)
    item = {**notice(), "url": "https://example.invalid/notice.pdf", "locator": "test page 1",
            "sha256": sha256(raw)}
    verify_notice(tmp_path, item)
    with pytest.raises(ValueError, match="provenance"):
        verify_notice(tmp_path, {**item, "file": "../notice.pdf"})
    p.write_bytes(b"changed")
    with pytest.raises(ValueError, match="fingerprint"):
        verify_notice(tmp_path, item)
