from __future__ import annotations

import gzip
import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest

from qtrade.backtest.research_safety import assess_holding, backtest_preflight
from qtrade.data.research_actions import (
    DIVIDEND_COLUMNS,
    RIGHTS_COLUMNS,
    parse_actions,
    reconcile_actions,
)
from qtrade.data.research_cohort import sha256
from qtrade.data.research_dividends import FIELDS, YEARS, read_dividends
from qtrade.data.research_event_review import crosscheck_dividends, review_references


def _html(*, cash="1", bonus="0", listing="--", rights=False, ex="2020-01-03"):
    columns = pd.MultiIndex.from_tuples([
        ("分红", "分红方案(每10股)" if i in (1, 2, 3) else c, c)
        for i, c in enumerate(DIVIDEND_COLUMNS)])
    data = [["2020-01-01", bonus, "0", cash, "实施", ex, "2020-01-02", listing, "查看"]]
    table = pd.DataFrame(data, columns=columns).to_html(index=False, table_id="sharebonus_1")
    rows = [["2020-01-01", "3", "5", "100000", ex, "2020-01-02", "2020-01-03",
             "2020-01-06", "2020-01-07", "1000", "查看"]] if rights else [["暂时没有数据！"] * 11]
    table += pd.DataFrame(rows, columns=pd.MultiIndex.from_tuples([("配股", c) for c in RIGHTS_COLUMNS])).to_html(
        index=False, table_id="sharebonus_2")
    return table.encode("gb18030")


def _parse(raw):
    return parse_actions(raw, code="sh.600000", start="2020-01-01", end="2024-12-31")


def _bars():
    return pd.DataFrame({"session_date": ["2020-01-02", "2020-01-03"],
                         "vendor_code": ["sh.600000"] * 2, "close": [10., 9.9], "preclose": [10., 9.9]})


def test_cash_units_pay_date_unknown_and_reference_check():
    actions = _parse(_html())
    e = actions["dividends"][0]
    assert e["cash_per_share_before_tax"] == .1
    assert e["share_multiplier"] == 1 and e["cash_pay_date"] is None
    result = reconcile_actions(_bars(), actions)
    assert result["issues"] == []
    assert result["unknown_cash_payment_dates"] == 1
    assert not result["independently_verified_total_return"]


def test_bonus_listing_and_rights_are_not_treated_as_free_cash():
    actions = _parse(_html(bonus="10", listing="2020-01-06", rights=True))
    assert actions["dividends"][0]["share_multiplier"] == 2
    assert actions["dividends"][0]["bonus_listing_date"] == "2020-01-06"
    assert actions["rights"][0]["rights_per_share"] == .3
    assert reconcile_actions(_bars(), actions)["issues"][0]["status"] == "rights_subscription_requires_review"


@pytest.mark.parametrize("kwargs", [{"cash": "nan"}, {"cash": "-1"}, {"bonus": "1", "listing": "2020-01-02"}, {"ex": "2020-01-02"}])
def test_bad_or_missing_action_values_fail(kwargs):
    with pytest.raises(ValueError):
        _parse(_html(**kwargs))


def test_future_events_are_not_joined_to_history():
    actions = _parse(_html(ex="2026-01-05"))
    assert actions["dividends"] == []
    assert reconcile_actions(_bars(), actions)["issues"][0]["status"] == "unexplained_reference_change"


def test_missing_listing_date_is_unknown_not_same_day_or_zero():
    event = _parse(_html(bonus="1"))["dividends"][0]
    assert event["bonus_listing_date"] is None
    assert "unknown_bonus_listing_date" in event["timing_issues"]


def test_bad_reference_is_not_corrected():
    frame = _bars()
    frame.loc[1, "preclose"] = 9
    before = frame.copy()
    result = reconcile_actions(frame, _parse(_html()))
    assert result["issues"][0]["status"] == "reference_mismatch"
    pd.testing.assert_frame_equal(frame, before)


def test_first_bar_event_needs_previous_price():
    result = reconcile_actions(_bars().iloc[1:].reset_index(drop=True), _parse(_html()))
    assert result["issues"][0]["status"] == "missing_event_or_previous_bar"


def test_existing_cohort_identity_matches_notice_scope():
    root = Path(__file__).resolve().parents[1]
    notices = json.loads((root / "research/short_term_reversal_v2/delisting_review_v1.json").read_bytes())
    assert len(notices["events"]) == 7


def _dividend():
    row = dict.fromkeys(FIELDS, "")
    row.update(code="sh.600000", dividPlanDate="2020-01-01", dividRegistDate="2020-01-02",
               dividOperateDate="2020-01-03", dividPayDate="2020-01-06",
               dividCashPsBeforeTax="0.1", dividStocksPs="0")
    return row


def _dividend_response():
    return {"code": "sh.600000", "kind": "dividends_by_operation_year", "years": [
        {"year": y, "fields": FIELDS, "rows": [list(_dividend().values())] if y == 2020 else []}
        for y in YEARS]}


def test_secondary_source_preserves_unknowns_and_rejects_duplicate_payments():
    payload = _dividend_response()
    rows = read_dividends(json.dumps(payload).encode(), "sh.600000")
    assert rows[0]["dividReserveToStockPs"] == ""
    payload["years"][0]["rows"] *= 2
    with pytest.raises(ValueError, match="duplicate"):
        read_dividends(json.dumps(payload).encode(), "sh.600000")


@pytest.mark.parametrize("fault", ["code", "years", "fields", "date"])
def test_dividend_response_contract(fault):
    payload = _dividend_response()
    if fault == "code":
        payload["code"] = "sh.600001"
    elif fault == "years":
        payload["years"].pop()
    elif fault == "fields":
        payload["years"][0]["fields"] = []
    else:
        payload["years"][0]["rows"][0][6] = "2021-01-03"
    with pytest.raises(ValueError):
        read_dividends(json.dumps(payload).encode(), "sh.600000")


def test_crosscheck_does_not_assume_same_day_payment_or_listing():
    actions = _parse(_html())
    before = json.dumps(actions)
    result = crosscheck_dividends(actions, [_dividend()])
    assert not result["issues"]
    assert result["events"][0]["cash_pay_date"] == "2020-01-06"
    assert result["events"][0]["warnings"] == ["second_source_missing_capitalization_per_share"]
    assert json.dumps(actions) == before
    row = _dividend()
    row["dividPayDate"] = ""
    assert crosscheck_dividends(actions, [row])["issues"][0]["reason"] == "missing_or_invalid_cash_pay_date"
    row["dividStocksPs"] = "0.1"
    assert any(i["reason"] == "missing_or_invalid_bonus_listing_date"
               for i in crosscheck_dividends(_parse(_html(bonus="1")), [row])["issues"])


def test_event_missing_or_conflicting_never_silently_selected():
    assert crosscheck_dividends(_parse(_html()), [])["issues"]
    row = _dividend()
    row["dividCashPsBeforeTax"] = "0.2"
    assert crosscheck_dividends(_parse(_html()), [row])["issues"][0]["reason"].startswith("provider_disagreement")


def test_reference_dividend_is_not_actual_cash_and_nonzero_index_supported():
    actions = _parse(_html(cash="30"))
    frame = _bars()
    frame["close"] = [46.1, 43.32]
    frame["preclose"] = [46.1, 43.32]
    frame.index = [10, 11]
    notice = {"code": "sh.600000", "ex_date": "2020-01-03", "actual_cash_per_share_before_tax": 3,
              "actual_share_multiplier": 1, "reference_cash_per_share": 2.784787,
              "reference_share_multiplier": 1, "url": "https://example.invalid/test-notice", "locator": "fixture"}
    result = review_references(frame, actions, [notice])
    assert not result["issues"]
    assert not result["independently_verified_total_return"]
    assert actions["dividends"][0]["cash_per_share_before_tax"] == 3
    notice["actual_cash_per_share_before_tax"] = 2.784787
    with pytest.raises(ValueError):
        review_references(frame, actions, [notice])


def _execution_bar():
    return {"session_date": "2020-01-03", "vendor_trade_status": "1", "observed_activity_blocked": False,
            "open": 10., "high": 10., "low": 10., "close": 10., "preclose": 10., "volume": 10000., "amount": 100000.}


def test_halted_positive_volume_and_delisted_holdings_never_create_cash():
    row = _execution_bar()
    row.update(vendor_trade_status="0", observed_activity_blocked=True, volume=1118342, amount=0)
    before = row.copy()
    status = assess_holding(day="2020-01-03", quantity=100, row=row)
    assert not status["market_data_eligible"] and status["market_value"] is None
    assert status["quantity"] == 100 and status["cash_change"] == 0
    assert row == before
    status = assess_holding(day="2020-01-03", quantity=100, row=_execution_bar(), delisting_date="2020-01-03")
    assert not status["market_data_eligible"] and status["valuation"] == "unresolved_claim"
    assert status["market_value"] is None and status["quantity"] == 100 and status["cash_change"] == 0


def test_future_delisting_is_not_a_prior_universe_exclusion():
    status = assess_holding(day="2020-01-03", quantity=100, row=_execution_bar(), delisting_date="2020-01-06")
    assert status["market_data_eligible"] and status["market_value"] == 1000
    missing = assess_holding(day="2020-01-03", quantity=100, row=None)
    assert missing["market_value"] is None and missing["cash_change"] == 0
    empty = assess_holding(day="2020-01-03", quantity=0, row=None, delisting_date="2020-01-03")
    assert empty["market_value"] == 0


@pytest.mark.parametrize("value", [None, float("nan"), 0, -1])
def test_unknown_activity_is_not_execution_permission(value):
    row = _execution_bar()
    row["volume"] = value
    assert not assess_holding(day="2020-01-03", quantity=100, row=row)["market_data_eligible"]


def test_backtest_preflight_reports_no_performance_not_zero_performance():
    report = backtest_preflight({"blockers": [{"reason": "unknown_action"}]})
    assert not report["strategy_executed"] and report["performance"] is None
    assert report["status"] == "blocked_before_execution" and report["orders"] == []
    assert report["blockers"][0]["reason"] == "unknown_action"


def _script(name):
    path = Path(__file__).resolve().parents[1] / "scripts" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_resume_reuses_verified_response_without_network(tmp_path, monkeypatch):
    collector = _script("collect_research_actions")
    normalized, prior, output = (tmp_path / name for name in ("n", "p", "o"))
    normalized.mkdir()
    prior.mkdir()
    raw_manifest = json.dumps({"schema": "historical_cohort_normalization_v1",
                               "cohort_sha256": "fixture", "records": [{"code": "sh.600000"}]}).encode()
    (normalized / "manifest.json").write_bytes(raw_manifest)
    raw = _html()
    (prior / "sh.600000.html.gz").write_bytes(gzip.compress(raw))
    (prior / "manifest.json").write_text(json.dumps({"normalized_manifest_sha256": sha256(raw_manifest), "records": [{
        "code": "sh.600000", "file": "sh.600000.html.gz", "sha256": sha256(raw), "fetched_at": "fixture"}]}))
    monkeypatch.setattr(collector.subprocess, "run", lambda *a, **k: pytest.fail("unexpected network process"))
    monkeypatch.setattr(collector.time, "sleep", lambda _: None)
    result = collector.collect(normalized, output, prior)
    assert result["errors"] == 0 and result["network_requests"] == 0 and result["reused_archives"] == 1
    with pytest.raises(FileExistsError):
        collector.collect(normalized, output, prior)
    (prior / "sh.600000.html.gz").write_bytes(gzip.compress(b"tampered"))
    result = collector.collect(normalized, tmp_path / "tampered", prior)
    assert result["errors"] == 1 and result["network_requests"] == 0


def test_offline_audit_preserves_all_inputs_and_blocks_incompatible_backtest(tmp_path):
    script = _script("review_research_events")
    n, a, d = (tmp_path / name for name in ("normalized", "actions", "dividends"))
    for directory in (n / "bars", a, d):
        directory.mkdir(parents=True)
    code = "sh.600000"
    frame = _bars().assign(observed_activity_blocked=False)
    path = n / "bars" / f"{code}.parquet"
    frame.to_parquet(path, index=False)
    record = {"code": code, "file": f"bars/{code}.parquet", "file_sha256": sha256(path.read_bytes()),
              "rows": 2, "quality_issues": [], "listing_end_review": {
                  "conflicts": [], "unexplained_missing_sessions": [], "delisting_date": None}}
    raw = json.dumps({"schema": "historical_cohort_normalization_v1", "records": [record]}).encode()
    (n / "manifest.json").write_bytes(raw)
    for directory, suffix, response, schema in (
        (a, ".html.gz", _html(), "research_actions_collection_v1"),
        (d, ".json.gz", json.dumps(_dividend_response()).encode(), "research_dividends_collection_v1"),
    ):
        (directory / (code + suffix)).write_bytes(gzip.compress(response))
        (directory / "manifest.json").write_text(json.dumps({"schema": schema,
            "normalized_manifest_sha256": sha256(raw), "records": [{"code": code,
                "file": code + suffix, "sha256": sha256(response)}]}))
    notice = tmp_path / "notices.json"
    notice.write_text(json.dumps({"schema": "retrospective_corporate_action_review_v1",
        "usage": "audit_only_not_point_in_time_features", "reference_notices": [], "halt_notices": []}))
    before = {p: sha256(p.read_bytes()) for p in tmp_path.rglob("*") if p.is_file()}
    report = script.review(n, a, d, notice)
    assert report["rows"] == 2 and report["securities"] == 1 and not report["blockers"]
    assert not backtest_preflight(report)["strategy_executed"]
    assert all(sha256(p.read_bytes()) == digest for p, digest in before.items())
    path.write_bytes(b"tampered")
    with pytest.raises(ValueError, match="fingerprint"):
        script.review(n, a, d, notice)


def test_module_entry_does_not_shadow_stdlib_http_or_import_live_runtime(tmp_path):
    result = subprocess.run([sys.executable, "-c", "import sys; import qtrade.data.research_dividends; "
        "assert 'qtrade.data.http' not in sys.modules; assert 'qtrade.core.config' not in sys.modules; "
        "assert 'qtrade.execution' not in sys.modules"], cwd=tmp_path, capture_output=True, timeout=10)
    assert result.returncode == 0, result.stderr.decode()
