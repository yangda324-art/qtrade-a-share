"""Isolated small-probe tests; runnable without app initialization or network."""
from __future__ import annotations

import importlib.util
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("smc_probe", ROOT / "src/qtrade/data/research_smc_probe.py")
probe = importlib.util.module_from_spec(spec)
spec.loader.exec_module(probe)


class ProbeTests(unittest.TestCase):
    def test_exact_index_calendar(self):
        row = ["2020-01-02", "10", "11", "12", "9", "unverified_activity"]
        result = probe.validate_index_rows([row], ["2020-01-02"])
        self.assertEqual(result[0]["close"], 11)
        self.assertNotIn("volume", result[0])
        for rows, dates in (([row, row], [row[0]]), ([], [row[0]]), ([row], ["2020-01-03"])):
            with self.assertRaises(ValueError):
                probe.validate_index_rows(rows, dates)

    def test_invalid_prices_fail_closed(self):
        for close in ("nan", "inf", "0", "-1", "99"):
            with self.assertRaises(ValueError):
                probe.validate_index_rows([["2020-01-02", "10", close, "12", "9"]], ["2020-01-02"])

    def test_tencent_prefix_is_explicit_not_missing_day_fill(self):
        old = ["2019-12-31", "10", "11", "12", "9"]
        current = ["2020-01-02", "10", "11", "12", "9"]
        rows, excluded = probe.index_window([old, current], ["2020-01-02"])
        self.assertEqual(excluded, 1)
        self.assertEqual([r["date"] for r in rows], ["2020-01-02"])
        for raw, days in (([old], ["2020-01-02"]), ([current, current], ["2020-01-02"]),
                          ([current, old], ["2020-01-02"]), ([current], ["2019-12-31"])):
            with self.assertRaises(ValueError):
                probe.index_window(raw, days)

    def test_calendar(self):
        calendar = json.loads((ROOT / "research/short_term_reversal_v2/exchange_calendar.json").read_text())
        dates = probe.sessions(calendar)
        self.assertEqual(len(dates), 1212)
        self.assertNotIn("2020-01-31", dates)
        self.assertNotIn("2025-01-02", dates)

    def test_report_period_is_not_publication(self):
        payload = {"result": {"data": {"report_list": {
            "20231231": {"publish_date": "2024-04-30", "data": [{"item_title": "fixture", "item_value": "2"}]},
            "20251231": {"publish_date": "2026-04-30", "data": [{"item_value": "future"}]}}}}}
        result = probe.financial_sample(payload)
        self.assertEqual(result["vendor_publish_date"], "2024-04-30")
        self.assertFalse(result["ready_for_historical_features"])
        self.assertNotIn("future", json.dumps(result))
        payload["result"]["data"]["report_list"]["20231231"]["publish_date"] = "20250419"
        result = probe.financial_sample(payload)
        self.assertEqual(result["vendor_publish_date"], "2025-04-19")
        self.assertEqual(result["vendor_publish_date_raw"], "20250419")
        self.assertFalse(result["original_vintage_verified"])
        payload["result"]["data"]["report_list"]["20231231"]["publish_date"] = "2023-12-31"
        with self.assertRaises(ValueError):
            probe.financial_sample(payload)

    def test_industry_change_is_not_known_at(self):
        result = probe.industry_sample({"records": [{"SECCODE": "600020", "VARYDATE": "2012-01-01", "F008C": "0"}]}, "600020")
        self.assertFalse(result["ready_for_historical_features"])
        self.assertEqual(result["records"][0]["F008C"], "0")
        self.assertFalse(probe.industry_sample({"records": []}, "600020")["publication_time_verified"])
        with self.assertRaises(ValueError):
            probe.industry_sample({"records": [{"SECCODE": "600020", "VARYDATE": "2025-01-01"}]}, "600020")

    def test_retroactive_industry_standard_is_flagged(self):
        result = probe.industry_sample({"records": [{"SECCODE": "600020", "VARYDATE": "2003-08-08",
                                                    "F002V": "CSRC 2012", "F001V": "008021"}]}, "600020")
        self.assertEqual(len(result["taxonomy_date_anomalies"]), 1)
        with self.assertRaises(ValueError):
            probe.industry_sample({"records": [{"SECCODE": "600020", "VARYDATE": "2024-02-31"}]}, "600020")

    def test_request_budget_stops_before_network(self):
        with tempfile.TemporaryDirectory() as temp:
            limits = {"http_requests": 0, "batch_wall_seconds": 300, "stop_after_consecutive_failures": 3}
            p = probe.Probe(Path(temp), limits)
            with (
                patch.object(probe.requests, "Session", side_effect=AssertionError("network forbidden")),
                self.assertRaises(RuntimeError),
            ):
                p.request("fixture", "https://example.invalid")

    def test_response_limit_and_failed_record(self):
        class Response:
            status_code = 200
            headers = {}
            def __enter__(self):
                return self
            def __exit__(self, *args):
                pass
            def iter_content(self, size):
                yield b"too large"
        class Session:
            def __enter__(self):
                return self
            def __exit__(self, *args):
                pass
            def request(self, *args, **kwargs):
                return Response()
        with tempfile.TemporaryDirectory() as temp:
            limits = {"http_requests": 2, "batch_wall_seconds": 300, "stop_after_consecutive_failures": 1,
                      "request_wall_seconds": 1, "response_bytes": 2, "batch_bytes": 10}
            p = probe.Probe(Path(temp), limits)
            with patch.object(probe.requests, "Session", Session):
                self.assertIsNone(p.request("fixture", "https://example.invalid"))
            self.assertEqual(p.records[0]["status"], "failed")
            self.assertTrue((Path(temp) / "fixture.record.json").exists())
            self.assertFalse((Path(temp) / "fixture.raw.gz").exists())
            with self.assertRaises(RuntimeError):
                p.request("blocked", "https://example.invalid")


if __name__ == "__main__":
    unittest.main()
