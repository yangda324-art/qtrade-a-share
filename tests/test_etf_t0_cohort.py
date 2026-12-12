from __future__ import annotations

import json
from datetime import date, timedelta
from pathlib import Path

import pytest

from scripts import collect_etf_t0_cohort as cohort

DAY = "2026-01-05"


def _rows(code: str = "sz.159985", day: str = DAY) -> list[list[str]]:
    rows = []
    for index, clock in enumerate(cohort.BAR_ENDS):
        qty = str(200 if index % 2 else 300)
        rows.append([day, day.replace("-", "") + clock.strftime("%H%M%S") + "000",
                     code, "1.000", "1.000", "1.000", "1.000", qty, qty + ".0000", "3"])
    return rows


def test_audit_accepts_exact_grid_and_per_bar_shares() -> None:
    check = cohort.audit_rows(_rows(), "159985.SZ", (DAY,))
    assert check["passes"]
    assert check["complete_sessions"] == 1
    assert check["first_bar_time"] == "20260105093500000"
    assert check["last_bar_time"] == "20260105150000000"


def test_audit_distinguishes_missing_duplicate_wrong_units_and_zero_volume() -> None:
    rows = _rows()
    rows[0][7] = "3"  # 300 shares reported as 3 lots.
    rows[1][7:9] = ["0", "0.0000"]
    rows[2][9] = "2"
    rows[3][1] = "20260105120000000"
    rows[4] = rows[5].copy()
    check = cohort.audit_rows(rows, "159985.SZ", (DAY, "2026-01-06"))
    assert not check["passes"]
    assert check["missing_days"] == ["2026-01-06"]
    assert check["partial_days"] == {DAY: ["09:50", "09:55"]}
    assert check["not_observed_bars"] == 50
    for key in ("amount_per_unit_outliers", "lot_scale_matches", "zero_volume", "duplicates",
                "wrong_code_or_adjustment", "unexpected_times"):
        assert check["counts"][key] == 1


def test_lunch_reset_does_not_make_a_cumulative_field_pass() -> None:
    rows = _rows()
    for index, row in enumerate(rows):
        total = (index % 24 + 1) * 100
        row[7:9] = [str(total), str(total)]
    check = cohort.audit_rows(rows, "159985.SZ", (DAY,))
    assert check["complete_sessions"] == 1
    assert not check["passes"]


def test_missing_adjustment_echo_still_needs_unadjusted_rows() -> None:
    rows = _rows()
    rows[-1][-1] = "2"
    payload = {"fields": cohort.FIELDS, "rows": rows, "fetched_at": "fixture", "header_adjustflag": ""}
    parsed = cohort._select_payload(json.dumps(payload).encode(), DAY, DAY)
    assert not cohort.audit_rows(parsed["rows"], "159985.SZ", (DAY,))["passes"]
    payload["header_adjustflag"] = "2"
    with pytest.raises(ValueError, match="unexpected query fields"):
        cohort._select_payload(json.dumps(payload).encode(), DAY, DAY)


def test_collect_writes_only_passed_symbols_and_rechecks_hashes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    first = {"symbol": "159985.SZ"}
    halted = {"symbol": "513500.SH", "known_trading_halts": [{"date": DAY}]}
    timeout = {"symbol": "510900.SH"}
    skipped = {"symbol": "513060.SH"}
    universe = {"candidates": [first, halted, timeout, skipped]}
    monkeypatch.setattr(cohort, "_protocol", lambda: (universe, (DAY,), {}))
    monkeypatch.setattr(cohort, "WINDOWS", ((DAY, DAY),))
    monkeypatch.setattr(cohort, "PAUSE_SECONDS", 0)
    monkeypatch.setattr(cohort, "FAILURE_LIMIT", 1)
    monkeypatch.setattr(cohort, "check_sdk", lambda sdk: None)

    def query(sdk: Path, *, code: str, start: str, end: str) -> bytes:
        assert start == end == DAY
        if code == "sh.510900":
            raise TimeoutError("test failure")
        assert code in {"sz.159985", "sh.513500"}
        return json.dumps({"fields": cohort.FIELDS, "rows": _rows(code), "fetched_at": "fixture",
                           "header_adjustflag": ""}).encode()

    monkeypatch.setattr(cohort, "query_minutes", query)
    output = tmp_path / "snapshot"
    result = cohort.collect(tmp_path / "test.whl", output=output)
    assert list(result["files"]) == ["159985.SZ"]
    assert result["records"]["513500.SH"]["reasons"] == ["documented_trading_halt"]
    assert result["records"]["510900.SH"]["requests"][0]["status"] == "request_failed"
    assert result["records"]["513060.SH"]["requests"][0]["status"] == "not_attempted"
    assert result["collection"]["attempts"] == 3
    assert (output / "manifest.json").is_file()
    assert len(list(output.glob("*.json.gz"))) == 1
    with pytest.raises(FileExistsError):
        cohort.collect(tmp_path / "test.whl", output=output)
    (output / "159985.SZ.json.gz").write_bytes(b"corrupt compressed file")
    with pytest.raises(ValueError, match="archive hash mismatch"):
        cohort.verify(output)


def test_screened_batch_checks_scope_and_only_selects_documented_symbols(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(cohort, "_reference_calendar", lambda: ((DAY,), "baseline"))
    source = tmp_path / "universe.json"
    item = {"symbol": "159920.SZ", "listed_on": "2012-10-22", "benchmark": "HSI", "sources": ["listing"]}
    target = {"provider": "BaoStock", "start_date": cohort.START, "end_date": cohort.END, "frequency": "5min",
              "adjustflag": "3", "expected_sessions": 213, "expected_bars_per_session": 48, "status": "not_requested"}
    universe = {"schema": cohort.SCREENED_SCHEMA, "status": "documentary_screen_only", "target_minutes": target,
                "candidates": [item, {**item, "symbol": "513550.SH", "benchmark": "Connect 50"}]}
    source.write_text(json.dumps(universe))
    chosen, sessions, binding = cohort._batch_protocol(source, ("159920.SZ",))
    assert chosen["candidates"] == [item]
    assert sessions == (DAY,)
    assert binding["baseline_manifest_sha256"] == "baseline"
    assert len(binding["universe_sha256"]) == 64
    with pytest.raises(ValueError, match="unscreened"):
        cohort._batch_protocol(source, ("159649.SZ",))
    with pytest.raises(ValueError, match="distinct"):
        cohort._batch_protocol(source, ("159920.SZ", "159920.SZ"))
    target["adjustflag"] = "2"
    source.write_text(json.dumps(universe))
    with pytest.raises(ValueError, match="frozen BaoStock scope"):
        cohort._batch_protocol(source, ("159920.SZ",))


def test_screened_batch_stops_failed_symbols_but_archives_complete_following_etf(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    second_day = "2026-01-06"
    symbols = ("513090.SH", "513800.SH", "520830.SH")
    universe = {"candidates": [{"symbol": symbol} for symbol in symbols]}
    monkeypatch.setattr(cohort, "_batch_protocol", lambda *_: (universe, (DAY, second_day), {}))
    monkeypatch.setattr(cohort, "WINDOWS", ((DAY, DAY), (second_day, second_day)))
    monkeypatch.setattr(cohort, "PAUSE_SECONDS", 0)
    monkeypatch.setattr(cohort, "check_sdk", lambda sdk: None)
    calls = []

    def query(sdk: Path, *, code: str, start: str, end: str) -> bytes:
        calls.append((code, start))
        if code == "sh.513800":
            raise TimeoutError("connection failed")
        rows = _rows(code, start)
        if code == "sh.513090":
            rows.pop()
        return json.dumps({"fields": cohort.FIELDS, "rows": rows, "fetched_at": "fixture",
                           "header_adjustflag": "3"}).encode()

    monkeypatch.setattr(cohort, "query_minutes", query)
    source, output = tmp_path / "universe.json", tmp_path / "snapshot"
    manifest = cohort.collect(tmp_path / "test.whl", output, universe_path=source, symbols=symbols)
    assert calls == [("sh.513090", DAY), ("sh.513800", DAY), ("sh.520830", DAY), ("sh.520830", second_day)]
    bad_quality, bad_network = (manifest["records"][symbol] for symbol in symbols[:2])
    assert bad_quality["requests"][0]["segment_audit"]["not_observed_bars"] == 1
    assert bad_quality["requests"][1]["reason"] == "earlier_segment_failed_quality"
    assert bad_quality["reasons"] == ["bar_coverage_or_quality"]
    assert bad_network["requests"][0]["status"] == "request_failed"
    assert bad_network["requests"][1]["reason"] == "earlier_segment_request_failed"
    assert list(manifest["files"]) == ["520830.SH"]
    assert manifest["collection"]["max_attempts"] == 6
    assert cohort.verify(output, universe_path=source, symbols=symbols) == json.loads(json.dumps(manifest))


def test_short_slices_partition_without_dropping_boundary_sessions() -> None:
    sessions = tuple((date.fromisoformat(DAY) + timedelta(days=i)).isoformat() for i in range(213))
    windows = cohort._slice_sessions(sessions, short_slices=True)
    assert [len(group) for _, _, group in windows] == [40, 40, 40, 40, 40, 13]
    assert tuple(day for _, _, group in windows for day in group) == sessions
    assert all((lo, hi) == (group[0], group[-1]) for lo, hi, group in windows)


@pytest.mark.parametrize("recover", [True, False])
def test_transport_retry_reuses_the_other_slices_and_never_retries_twice(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, recover: bool,
) -> None:
    second_day = "2026-01-06"
    symbols = ("513090.SH",)
    universe = {"candidates": [{"symbol": symbols[0]}]}
    monkeypatch.setattr(cohort, "_batch_protocol", lambda *_: (universe, (DAY, second_day), {}))
    monkeypatch.setattr(cohort, "WINDOWS", ((DAY, DAY), (second_day, second_day)))
    monkeypatch.setattr(cohort, "PAUSE_SECONDS", 0)
    monkeypatch.setattr(cohort, "check_sdk", lambda sdk: None)
    calls: list[str] = []

    def query(sdk: Path, *, code: str, start: str, end: str) -> bytes:
        calls.append(start)
        if start == second_day and (calls.count(second_day) == 1 or not recover):
            raise ValueError("BaoStock query 10002007: receive error")
        return json.dumps({"fields": cohort.FIELDS, "rows": _rows(code, start), "fetched_at": "fixture",
                           "header_adjustflag": "3"}).encode()

    monkeypatch.setattr(cohort, "query_minutes", query)
    report = cohort.collect(tmp_path / "test.whl", tmp_path / "snapshot", universe_path=tmp_path / "universe.json",
                            symbols=symbols, retry_transport=True)
    assert calls == [DAY, second_day, second_day]
    assert report["collection"]["attempts"] == 3
    assert report["collection"]["transport_retries"] == 1
    assert bool(report["files"]) is recover
    request = report["records"][symbols[0]]["requests"][1]
    assert "10002007" in request["first_transport_error"]
    assert request["status"] == ("received" if recover else "request_failed")
