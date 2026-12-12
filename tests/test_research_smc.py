"""Deterministic SMC research tests, independently runnable without app setup."""
from __future__ import annotations

import copy
import importlib.util
import unittest
from datetime import date, timedelta
from pathlib import Path

spec = importlib.util.spec_from_file_location("research_smc", Path(__file__).resolve().parents[1] / "src/qtrade/strategies/research_smc.py")
smc = importlib.util.module_from_spec(spec)
spec.loader.exec_module(smc)
CODE = "sh.600020"


def fixture(count: int = 170) -> tuple[list[dict], list[str], list[dict]]:
    sessions = []
    day = date(2020, 1, 6)
    while len(sessions) < count:
        if day.weekday() < 5:
            sessions.append(day.isoformat())
        day += timedelta(days=1)
    rows, benchmark = [], []
    for i, day in enumerate(sessions):
        close = 100 + i * 0.05
        rows.append({"session_date": day, "vendor_code": CODE, "adjustflag": "3", "open": close - 0.02,
                     "high": close + 0.5, "low": close - 0.5, "close": close, "preclose": close - 0.05,
                     "volume": 2_000_000, "amount": 200_000_000, "vendor_trade_status": "1",
                     "vendor_is_st": "0", "observed_activity_blocked": False})
        benchmark.append({"date": day, "open": 1000 + i, "close": 1001 + i, "high": 1002 + i, "low": 999 + i})
    rows[140].update(open=106.97, high=107.5, low=105.3, close=107.3)
    rows[141].update(open=107.3, high=108.0, low=106.9, close=107.8)
    reference(rows)
    return rows, sessions, benchmark


def reference(rows: list[dict]) -> None:
    for a, b in zip(rows, rows[1:], strict=False):
        b["preclose"] = a["close"]


def run(rows: list[dict], sessions: list[str], benchmark: list[dict], **kwargs) -> dict:
    return smc.scan_symbol(CODE, rows, sessions, benchmark, **kwargs)


class SMCTests(unittest.TestCase):
    def test_expected_sweep_and_next_session_intent(self):
        rows, days, index = fixture()
        result = run(rows, days, index)
        signal = result["signals"][0]
        self.assertEqual(signal["sweep_date"], days[140])
        self.assertEqual(signal["confirmed_on"], days[141])
        self.assertEqual(signal["earliest_entry_session"], days[142])
        self.assertEqual(signal["high5"], 107.5)
        self.assertAlmostEqual(signal["sweep_atr_prior14"], 1.0)
        self.assertIsNone(result["performance"])
        self.assertEqual(result["orders"], [])

    def test_prefix_invariance_and_no_same_day_confirmation(self):
        rows, days, index = fixture()
        full = run(rows, days, index)
        for stop in (139, 140, 141, 145):
            prefix = run(rows[:stop+1], days, index[:stop+1], end=days[stop])
            self.assertEqual(prefix["signals"], [s for s in full["signals"] if s["confirmed_on"] <= days[stop]])
            self.assertEqual(prefix["events"], [e for e in full["events"] if e["date"] <= days[stop]])
        self.assertEqual(run(rows[:141], days, index[:141], end=days[140])["signals"], [])

    def test_future_prices_and_events_cannot_change_past(self):
        rows, days, index = fixture()
        before = run(rows, days, index, end=days[141])
        for row in rows[142:]:
            for key in ("open", "high", "low", "close", "preclose"):
                row[key] *= 10
        for row in index[142:]:
            for key in ("open", "high", "low", "close"):
                row[key] *= 10
        after = run(rows, days, index, end=days[141], ex_dates={days[150]})
        self.assertEqual(before, after)

    def test_weekly_values_exclude_current_week(self):
        rows, days, index = fixture()
        signal = run(rows, days, index)["signals"][0]
        self.assertEqual(signal["trend"]["prior_week_end"], days[139])
        self.assertEqual(signal["trend"]["prior_week_close"], rows[139]["close"])
        self.assertLess(smc._week(signal["trend"]["prior_week_end"]), smc._week(signal["confirmed_on"]))

    def test_holiday_shortened_complete_week(self):
        rows, days, index = fixture()
        # Synthetic exchange holiday: Thursday becomes the last session of prior week.
        day = days[139]
        rows.pop(139)
        days.remove(day)
        index.pop(139)
        reference(rows)
        signal = run(rows, days, index)["signals"][0]
        self.assertEqual(signal["trend"]["prior_week_end"], days[138])

    def test_first_partial_week_is_not_a_completed_week(self):
        rows, days, index = fixture()
        complete = run(rows, days, index)["skip_reason_counts"]["weekly_trend_warmup"]
        partial = run(rows[1:], days[1:], index[1:])["skip_reason_counts"]["weekly_trend_warmup"]
        self.assertEqual(complete, 100)
        self.assertEqual(partial, 104)

    def test_invalidated_before_same_bar_breakout(self):
        rows, days, index = fixture()
        rows[141]["low"] = 105.2
        result = run(rows, days, index)
        self.assertFalse(result["signals"])
        self.assertEqual(next(e["kind"] for e in result["events"] if e["date"] == days[141]), "invalidated")

    def test_five_session_deadline_inclusive(self):
        for offset, expected in ((5, True), (6, False)):
            rows, days, index = fixture()
            rows[141].update(open=107.0, close=107.1, low=106.5, high=107.4)
            rows[140 + offset].update(open=107.4, close=107.9, low=106.5, high=108.0)
            reference(rows)
            result = run(rows, days, index)
            self.assertEqual(bool(result["signals"]), expected)
            if not expected:
                self.assertTrue(any(e["kind"] == "expired" for e in result["events"]))

    def test_h5_is_fixed_not_rolling(self):
        rows, days, index = fixture()
        rows[141].update(open=107.0, high=110.0, low=106.5, close=107.4)
        rows[142].update(open=107.4, high=108.0, low=106.5, close=107.8)
        reference(rows)
        signal = run(rows, days, index)["signals"][0]
        self.assertEqual(signal["high5"], 107.5)
        self.assertEqual(signal["confirmed_on"], days[142])

    def test_benchmark_missing_fails_closed(self):
        rows, days, index = fixture()
        index.pop(141)
        result = run(rows, days, index)
        self.assertFalse(result["signals"])
        self.assertIn("benchmark_missing_or_invalid", next(e["reasons"] for e in result["events"] if e["kind"] == "confirmation_filtered"))

    def test_benchmark_downtrend_blocks(self):
        rows, days, index = fixture()
        for i, row in enumerate(index):
            row.update(open=2000-i, high=2001-i, low=1998-i, close=1999-i)
        result = run(rows, days, index)
        self.assertFalse(result["signals"])
        self.assertIn("benchmark_not_above_ma", next(e["reasons"] for e in result["events"] if e["kind"] == "confirmation_filtered"))

    def test_exright_resets_pending_and_warmup(self):
        rows, days, index = fixture()
        result = run(rows, days, index, ex_dates={days[141]})
        self.assertFalse(result["signals"])
        reset = next(e for e in result["events"] if e["kind"] == "reset")
        self.assertEqual(reset["reason"], "ex_right_structure_reset")
        self.assertEqual(reset["cancelled_sweep"], days[140])
        self.assertGreater(result["skip_reason_counts"]["weekly_trend_warmup"], 0)

    def test_unexplained_reference_jump_is_not_a_signal(self):
        rows, days, index = fixture()
        rows[141]["preclose"] -= 1
        result = run(rows, days, index)
        self.assertFalse(result["signals"])
        self.assertIn("unexplained_reference_change_reset", result["skip_reason_counts"])

    def test_missing_bar_halt_st_and_invalid_activity_cancel(self):
        for field, value in (("vendor_trade_status", "0"), ("vendor_is_st", "1"), ("amount", float("nan")),
                             ("observed_activity_blocked", None), ("volume", 0), ("high", 1)):
            rows, days, index = fixture()
            rows[141][field] = value
            result = run(rows, days, index)
            self.assertFalse(result["signals"], (field, value))
            self.assertTrue(any(e["kind"] == "reset" and e["cancelled_sweep"] == days[140] for e in result["events"]))
        rows, days, index = fixture()
        rows.pop(141)
        self.assertFalse(run(rows, days, index)["signals"])

    def test_unknown_st_is_not_normal(self):
        rows, days, index = fixture()
        rows[140]["vendor_is_st"] = None
        self.assertFalse(run(rows, days, index)["signals"])

    def test_low_amount_not_rescued_by_same_day_spike(self):
        rows, days, index = fixture()
        for row in rows[:140]:
            row["amount"] = 1000
        rows[140]["amount"] = 10_000_000_000
        self.assertFalse(run(rows, days, index)["signals"])

    def test_no_sweep_on_touch_without_break(self):
        rows, days, index = fixture()
        rows[140]["low"] = min(r["low"] for r in rows[120:140])
        self.assertFalse(run(rows, days, index)["signals"])

    def test_sweep_depth_uses_prior_atr_not_inflated_same_day_range(self):
        rows, days, index = fixture()
        rows[140]["low"] = min(r["low"] for r in rows[120:140]) - 1.1
        result = run(rows, days, index)
        self.assertFalse(any(e["kind"] == "sweep" and e["date"] == days[140] for e in result["events"]))

    def test_invalid_identity_adjustment_duplicates_rejected(self):
        for field, value in (("vendor_code", "sz.000006"), ("adjustflag", "2")):
            rows, days, index = fixture()
            rows[0][field] = value
            with self.assertRaises(ValueError):
                run(rows, days, index)
        rows, days, index = fixture()
        rows.insert(1, copy.deepcopy(rows[0]))
        with self.assertRaises(ValueError):
            run(rows, days, index)

    def test_scan_rejects_oversized_or_unordered_inputs(self):
        rows, days, index = fixture()
        with self.assertRaises(ValueError):
            run(rows * 10, days, index)
        with self.assertRaises(ValueError):
            run(rows, days, index * 10)
        with self.assertRaises(ValueError):
            run(rows[::-1], days, index)
        with self.assertRaises(ValueError):
            run(rows, days[::-1], index)

    def test_cannot_extend_sweep_by_replacing_it(self):
        rows, days, index = fixture()
        rows[141].update(open=107.0, close=107.1, low=105.3, high=107.4)
        reference(rows)
        result = run(rows, days, index, end=days[141])
        self.assertEqual(result["pending_at_end"]["date"], days[140])
        self.assertEqual(result["event_counts"]["sweep"], 1)

    def test_entry_price_guards_are_not_fills(self):
        rows, days, index = fixture()
        intent = run(rows, days, index)["signals"][0]
        good = smc.entry_constraints(intent, days[142], 107.8)
        self.assertTrue(good["price_checks_passed"])
        self.assertFalse(good["executable"])
        for day, price, reason in ((days[141], 107.8, "not_exact_next_session"),
                                   (days[143], 107.8, "not_exact_next_session"),
                                   (days[142], intent["stop_reference"], "open_at_or_below_stop"),
                                   (days[142], 120, "gap_above_chase_limit"),
                                   (days[142], float("nan"), "invalid_price")):
            self.assertEqual(smc.entry_constraints(intent, day, price)["reason"], reason)
        intent["stop_reference"] = 95
        self.assertEqual(smc.entry_constraints(intent, days[142], 107.8)["reason"], "stop_distance_too_wide")


if __name__ == "__main__":
    unittest.main()
