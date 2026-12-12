"""No-network tests for bounded SMC inputs and deterministic sample selection."""
from __future__ import annotations

import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("smc_inputs_tests", ROOT / "src/qtrade/data/research_smc_inputs.py")
data = importlib.util.module_from_spec(spec)
spec.loader.exec_module(data)


class SMCInputTests(unittest.TestCase):
    def test_code_selection_ignores_profit_and_future_delisting(self):
        records = [{"code": code} for code in ["sh.600020", "sh.600076", "sh.600105", "sh.600118", "sh.600999",
                                               "sz.000006", "sz.000031", "sz.000150", "sz.000999",
                                               "sz.300027", "sz.300058", "sz.300999", "sh.688037", "sh.688999"]]
        expected = data.choose_codes(records)
        for i, row in enumerate(records):
            row.update(profit=999 * i, future_delisting="2024-01-01")
        self.assertEqual(data.choose_codes(records[::-1]), expected)
        self.assertEqual(len(expected), 10)
        self.assertIn("sz.000150", expected)

    def test_missing_stratum_and_duplicates_rejected(self):
        for records in ([], [{"code": "sh.600020"}] * 2):
            with self.assertRaises(ValueError):
                data.choose_codes(records)

    def test_mutated_budget_rejected_before_loading(self):
        with self.assertRaises(ValueError):
            data.validate_protocol(ROOT, {"schema": "smc_daily_signal_check_v1", "period": ["2020-01-01", "2025-12-31"]}, {})

    def test_hash_rejects_symlink(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            source = root / "fixture.json"
            source.write_text(json.dumps({"fixture": True}))
            link = root / "link.json"
            link.symlink_to(source)
            self.assertEqual(len(data.file_hash(source)), 64)
            with self.assertRaises(ValueError):
                data.file_hash(link)

    def test_reader_filters_out_later_prices(self):
        import pyarrow as pa
        import pyarrow.parquet as pq

        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            relative = f"{data.STUDY}/normalization_v1/bars/sh.600020.parquet"
            path = root / relative
            path.parent.mkdir(parents=True)
            pq.write_table(pa.table({"session_date": ["2020-01-02", "2023-01-03", "2025-01-02"],
                                     "close": [1.0, 999.0, 9999.0]}), path)
            selected = {"code": "sh.600020", "path": relative, "sha256": data.file_hash(path), "source_rows": 3}
            self.assertEqual(data.load_symbol(root, selected, data.PERIOD), [{"session_date": "2020-01-02", "close": 1.0}])
            selected["sha256"] = "bad"
            with self.assertRaises(ValueError):
                data.load_symbol(root, selected, data.PERIOD)


if __name__ == "__main__":
    unittest.main()
