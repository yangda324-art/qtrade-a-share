from __future__ import annotations

import ast
import copy
import hashlib
import importlib.util
import json
from pathlib import Path

import pandas as pd
import pytest

from qtrade.backtest.momentum_accounting import reconcile_momentum, run_momentum
from qtrade.strategies.research_momentum import RULES, MomentumHistory

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "research/momentum_entry_guard_v1/baseline"
CODE = "sh.600000"


def module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


old_signal = module("guard_original_signal", BASE / "research_momentum.py")
old_engine = module("guard_original_engine", BASE / "momentum_accounting.py")
old_engine.MomentumHistory = old_signal.MomentumHistory


def fixture(values):
    days = pd.bdate_range("2020-01-02", periods=len(values)).strftime("%Y-%m-%d").tolist()
    rows = [dict(session_date=d, vendor_code=CODE, adjustflag="3", open=v, close=v,
                 preclose=values[i - 1] if i else v, volume=1000000, amount=10000000,
                 vendor_trade_status="1", vendor_is_st="0", observed_activity_blocked=False)
            for i, (d, v) in enumerate(zip(days, values, strict=True))]
    return days, rows


def update_pair(rows, events=None):
    a, b, pairs = old_signal.MomentumHistory(CODE), MomentumHistory(CODE), []
    events = events or {}
    for r in rows:
        day = r["session_date"]
        old, new = a.update(day, r, events.get(day)), b.update(day, r, events.get(day))
        for key in old:
            if key != "buy":
                assert old[key] == new[key]
        assert new["base_buy"] == old["buy"]
        assert not (new["buy"] and new["exit"])
        if new["buy"]:
            assert old["buy"] and new["signal_value"] >= new["ma20"]
        pairs.append((old, new))
    return pairs


def run(days, rows, *, old=False, end=None, start=None):
    fn = old_engine.run_momentum if old else run_momentum
    return fn({CODE: pd.DataFrame(rows)}, [], {}, days,
              start=start or days[0], end=end or days[-1])


def test_conflicting_raw_buy_is_filtered_without_changing_exit_score_or_history():
    days, rows = fixture([10.] + [12.] * 50 + [11.5] * 15)
    old, new = update_pair(rows)[60]
    assert old["buy"] and old["exit"]
    assert new["base_buy"] and new["entry_ma20_blocked"] and not new["buy"]
    assert new["signal_value"] < new["ma20"] and new["exit"]
    result = run(days, rows, start=days[60])
    assert not result["journal"]
    assert result["entry_guard_audit"] and all(c["blocked"] for c in result["entry_guard_audit"])


def test_equal_to_MA20_is_allowed_not_strict_above():
    _, rows = fixture([10.] + [11.] * 60)
    old, new = update_pair(rows)[-1]
    assert old["buy"] and new["buy"] and not new["exit"]
    assert new["signal_value"] == new["ma20"]


def test_above_ma_and_no_conflict_produces_identical_account_and_no_other_changes():
    days, rows = fixture([10. + i * .02 for i in range(69)])
    update_pair(rows)
    old, new = run(days, rows, old=True), run(days, rows)
    audit = new.pop("entry_guard_audit")
    assert audit and all(c["buy"] and not c["blocked"] for c in audit)
    assert old == new


@pytest.mark.parametrize("ma", [float("nan"), float("inf")])
def test_nonfinite_ma_cannot_create_buy(monkeypatch, ma):
    import qtrade.strategies.research_momentum as strategy

    _, rows = fixture([10.] + [11.] * 60)
    h = MomentumHistory(CODE)
    for row in rows[:-1]:
        h.update(row["session_date"], row)
    monkeypatch.setattr(strategy, "fmean", lambda values: ma)
    result = h.update(rows[-1]["session_date"], rows[-1])
    assert result["base_buy"] and not result["buy"] and result["entry_ma20_blocked"]


def test_missing_or_insufficient_ma_cannot_buy():
    _, rows = fixture([10.] + [11.] * 19)
    h = MomentumHistory(CODE)
    for r in rows[:19]:
        result = h.update(r["session_date"], r)
        assert result["ma20"] is None and not result["buy"]
    result = h.update(rows[19]["session_date"], None)
    assert not result["buy"] and result["ma20"] is None


def falling_after_entry():
    days, rows = fixture([10. + i * .02 for i in range(61)] + [10.7] * 9)
    rows[61]["open"] = 11.22
    return days, rows


def test_close_falls_only_after_buy_still_exits_next_session_not_future_filtered():
    days, rows = falling_after_entry()
    result = run(days, rows)
    fills = [j for j in result["journal"] if j["kind"] == "fill"]
    assert fills[0]["side"] == "buy" and fills[0]["date"] == days[61]
    assert fills[1]["side"] == "sell" and fills[1]["date"] == days[62]
    c = next(c for c in result["entry_guard_audit"] if c["date"] == days[60])
    assert not c["blocked"] and c["signal_value"] >= c["ma20"]
    assert result["decisions"][61]["pending_exits"][CODE]["date"] == days[61]
    assert result["completed_cycles"][0]["holding_sessions"] == 2
    assert reconcile_momentum(result, [], {CODE: pd.DataFrame(rows)}, {})["journal_exact"]


def test_current_close_and_future_prices_do_not_change_this_mornings_fill():
    days, rows = falling_after_entry()
    a = run(days, rows, end=days[61])
    altered = copy.deepcopy(rows)
    altered[61]["close"] = 13.
    altered[61]["volume"] = 1
    b = run(days, altered, end=days[61])
    assert a["journal"] == b["journal"]
    altered[69]["close"] = 999.
    c = run(days, altered, end=days[61])
    assert b["journal"] == c["journal"]


def test_failed_exit_keeps_retrying_even_after_price_recovers():
    days, rows = falling_after_entry()
    rows[62]["vendor_trade_status"] = "0"
    for i in range(63, len(rows)):
        rows[i]["open"] = rows[i]["close"] = 11.4
        rows[i]["preclose"] = 10.7 if i == 63 else 11.4
    old, new = run(days, rows, old=True, end=days[64]), run(days, rows, end=days[64])
    assert old["journal"] == new["journal"]
    attempts = [a for a in new["attempts"] if a["side"] == "sell"]
    assert [a["date"] for a in attempts] == days[62:65]
    assert attempts[0]["reason"] == "halt_or_ambiguous_activity"
    assert attempts[1]["reason"] == "T1_listing_or_prior_volume_limit"
    assert attempts[2]["filled"] > 0
    assert {a["signal_date"] for a in attempts} == {days[61]}


def test_no_cooldown_added_reentry_can_follow_recovery():
    days, rows = falling_after_entry()
    for i in range(62, len(rows)):
        rows[i]["open"] = rows[i]["close"] = 11.4
        rows[i]["preclose"] = 10.7 if i == 62 else 11.4
    result = run(days, rows)
    buys = [j["date"] for j in result["journal"] if j["kind"] == "fill" and j["side"] == "buy"]
    assert buys[:2] == [days[61], days[63]]


def test_dividend_and_split_use_same_total_return_coordinate_for_both_conditions():
    days, rows = fixture([10.] + [12.] * 50 + [11.5] * 15)
    event = dict(code=CODE, announcement_date=days[58], ex_date=days[60],
                 share_multiplier=2., cash_per_share_before_tax=1.)
    for i in range(60, len(rows)):
        for field in ("open", "close", "preclose"):
            rows[i][field] = (rows[i][field] - 1) / 2
    pairs = update_pair(rows, {days[60]: event})
    assert pairs[60][1]["score"] == pytest.approx(.15)
    assert pairs[60][1]["entry_ma20_blocked"]


def test_baseline_snapshots_exact_and_rules_unchanged():
    protocol = json.loads((ROOT / "research/fixed_momentum_v1/protocol.json").read_bytes())
    for path in ("strategies/research_momentum.py", "backtest/momentum_accounting.py"):
        snap = BASE / Path(path).name
        assert hashlib.sha256(snap.read_bytes()).hexdigest() == protocol["code_sha256"]["src/qtrade/" + path]
    assert RULES == protocol["rules"] == old_signal.RULES


def test_engine_AST_changes_are_audit_only_not_execution_or_risk():
    class WithoutAudit(ast.NodeTransformer):
        def visit_AnnAssign(self, node):
            return None if isinstance(node.target, ast.Name) and node.target.id == "entry_checks" else self.generic_visit(node)

        def visit_Expr(self, node):
            if (isinstance(node.value, ast.Call) and isinstance(node.value.func, ast.Attribute)
                    and isinstance(node.value.func.value, ast.Name) and node.value.func.value.id == "entry_checks"):
                return None
            return self.generic_visit(node)

        def visit_Dict(self, node):
            keep = [(k, v) for k, v in zip(node.keys, node.values, strict=True)
                    if not (isinstance(k, ast.Constant) and k.value == "entry_guard_audit")]
            node.keys, node.values = [k for k, _ in keep], [v for _, v in keep]
            return self.generic_visit(node)

    before = ast.parse((BASE / "momentum_accounting.py").read_text())
    after = ast.parse((ROOT / "src/qtrade/backtest/momentum_accounting.py").read_text())
    assert ast.dump(before, include_attributes=False) == ast.dump(WithoutAudit().visit(after), include_attributes=False)
