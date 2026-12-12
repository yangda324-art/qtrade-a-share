"""Offline temporal regression tests; no trading-app imports or user-data writes."""
from __future__ import annotations

import json
import unittest
from pathlib import Path

from fetch_evidence import ROOT, load
from review_evidence import first_session_after, select_financial_version

probe = load("test_ledger_probe", ROOT / "src/qtrade/data/research_smc_probe.py")
CALENDAR = probe.sessions(json.loads((ROOT / "research/short_term_reversal_v2/exchange_calendar.json").read_text()))


def versions() -> list[dict]:
    return [{"kind": "financial", "symbol": "300027", "period_end": "2023-06-30",
             "metric": "nonrecurring_excluded", "value_cny": value,
             "publication_date": published, "available_from_session": available}
            for value, published, available in (("-146636441.55", "2023-08-30", "2023-08-31"),
                                                 ("-149881024.24", "2023-10-27", "2023-10-30"))]


def select(rows: list[dict], day: str) -> dict | None:
    return select_financial_version(rows, "300027", "2023-06-30", "nonrecurring_excluded", day, CALENDAR)


class DisclosureTests(unittest.TestCase):
    def test_holiday_and_weekend_release(self):
        self.assertEqual(first_session_after("2024-04-30", CALENDAR), "2024-05-06")
        self.assertEqual(first_session_after("2024-04-27", CALENDAR), "2024-04-29")
        self.assertEqual(first_session_after("2024-04-11", CALENDAR), "2024-04-12")

    def test_unknown_calendar_fails_closed(self):
        for day in ("2019-12-31", "2024-12-31", "2025-04-19"):
            with self.assertRaises(ValueError):
                first_session_after(day, CALENDAR)

    def test_invalid_calendar(self):
        for calendar in ([], ["2024-01-03", "2024-01-02"], ["2024-01-02", "2024-01-02"]):
            with self.assertRaises(ValueError):
                first_session_after("2024-01-02", calendar)

    def test_original_not_available_before_disclosure(self):
        self.assertIsNone(select(versions(), "2023-08-29"))
        self.assertIsNone(select(versions(), "2023-08-30"))

    def test_original_then_revised_value(self):
        self.assertEqual(select(versions(), "2023-08-31")["value_cny"], "-146636441.55")
        self.assertEqual(select(versions(), "2023-10-27")["value_cny"], "-146636441.55")
        self.assertEqual(select(versions(), "2023-10-30")["value_cny"], "-149881024.24")

    def test_wrong_symbol_period_or_metric_not_joined(self):
        for key, other in (("symbol", "000006"), ("period_end", "2023-12-31"), ("metric", "revenue")):
            rows = versions()
            for row in rows:
                row[key] = other
            self.assertIsNone(select(rows, "2023-10-30"))

    def test_industry_snapshot_is_not_a_financial_version(self):
        self.assertIsNone(select([{"kind": "industry_snapshot", "effective_from": None}], "2023-10-30"))

    def test_ambiguous_versions_fail_closed(self):
        rows = versions()
        rows.append(dict(rows[0], value_cny="123"))
        with self.assertRaises(ValueError):
            select(rows, "2023-10-30")

    def test_backdated_availability_fails_closed(self):
        rows = versions()
        rows[1]["available_from_session"] = "2023-06-30"
        with self.assertRaises(ValueError):
            select(rows, "2023-10-30")

    def test_report_end_is_not_publication(self):
        rows = versions()
        rows[0]["publication_date"] = "2023-06-30"
        rows[0]["available_from_session"] = "2023-07-03"
        with self.assertRaises(ValueError):
            select(rows, "2023-10-30")

    def test_nonfinite_value_rejected(self):
        for value in ("NaN", "Infinity", "-Infinity"):
            rows = versions()
            rows[0]["value_cny"] = value
            with self.assertRaises(ValueError):
                select(rows, "2023-10-30")

    def test_asof_must_be_a_covered_session(self):
        with self.assertRaises(ValueError):
            select(versions(), "2023-10-29")

    def test_reviewed_erratum_direction(self):
        reviewed = json.loads(Path(__file__).with_name("review_inputs.json").read_text())
        self.assertEqual(reviewed["erratum"]["correct_before_adjustment"], "-981811954.07")
        self.assertEqual(reviewed["erratum"]["correct_after_adjustment"], "-981144436.87")
        self.assertIsNone(reviewed["industry"]["effective_from"])
        self.assertFalse(reviewed["industry"]["continuous_membership_verified"])


if __name__ == "__main__":
    unittest.main()
