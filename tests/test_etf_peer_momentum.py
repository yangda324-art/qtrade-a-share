from __future__ import annotations

import gzip
import json
from datetime import date, datetime, timedelta
from decimal import Decimal as D
from pathlib import Path

import pytest

from qtrade.backtest.etf_peer_momentum import decision, prediction
from qtrade.data.research_etf_flow import FlowBar
from qtrade.data.research_etf_minutes import BAR_ENDS, SHANGHAI
from qtrade.strategies.etf_peer_momentum import PEERS, select
from scripts import run_etf_peer_momentum as runner


def test_within_theme_only_and_no_tie_breaking() -> None:
    moves = dict(zip("abcdefg", [-7, -6, -5, -4, -3, -2, -1], strict=True))
    picks = select(moves)
    assert picks["leaders"] == ("f", "g")
    assert picks["laggards"] == ("a", "b")
    assert sum(picks["relative"].values()) == 0
    assert select({k: v + 10 for k, v in moves.items()}) == picks
    assert select({**moves, "g": -2})["skip"] is None
    for key in ("f", "b"):
        tied = select({**moves, key: -3 if key == "f" else -5})
        assert tied["skip"] == "cutoff_tie"
        assert not tied["leaders"] and not tied["laggards"]
    assert select({**moves, "e": None})["skip"] == "missing_opening"


def test_ic_is_paired_equally_across_themes_and_dates() -> None:
    days = tuple(str(d) for d in range(20))
    rows = []
    for theme, members in PEERS.items():
        for day in days:
            moves = {s: i for i, s in enumerate(members)}
            sign = 1 if theme == "health" else -1
            labels = {s: sign * i for s, i in moves.items()}
            if day == "1" and theme == "health":
                labels[members[0]] = None
            if day == "2" and theme == "tech":
                labels = dict.fromkeys(members, 0)
            rows.append(dict(theme=theme, day=day, moves=moves, gross_bp=labels, **select(moves)))
    report = prediction(rows, days)
    assert report["common_days"] == 18
    assert report["themes"]["health"]["ic"]["value"] == 1
    assert report["themes"]["tech"]["ic"]["value"] == -1
    assert report["paired"]["ic"]["value"] == 0
    assert report["paired"]["excess"]["value"] == pytest.approx(0.5)
    assert report["paired"]["spread"]["ci95"] == pytest.approx([1, 1])
    with pytest.raises(ValueError, match="Unpaired"):
        prediction(rows[:-1], days)


def test_no_replacement_after_failed_buy_or_filtering_on_later_missing_label(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    members = [s for group in PEERS.values() for s in group]
    dates = [date(2026, 3, 2) + timedelta(days=i) for i in range(22)]
    days = tuple(d.isoformat() for d in dates)
    missing = PEERS["tech"][-1]

    def sessions(symbol: str, calendar: tuple[str, ...]) -> list[tuple]:
        result = []
        for day in dates:
            bars = []
            for i, t in enumerate(BAR_ENDS):
                px = D(10) + D(members.index(symbol)) / 100 if i == 5 else D(10)
                bad = symbol == missing and day == dates[-1] and i == 42
                bars.append(
                    FlowBar(
                        datetime.combine(day, t, SHANGHAI),
                        px,
                        px,
                        px,
                        px,
                        2000000,
                        D(1) if bad else px * 2000000,
                    )
                )
            result.append(tuple(bars))
        return result

    monkeypatch.setattr(runner, "_sessions", sessions)
    entries = {s: s for s in members + [f"idle{i}" for i in range(19)]}
    w = runner.Window("test", days[-2], days[-1], 2)
    result = runner.evaluate(tmp_path, w, entries, days)
    leaders = result["accounts"]["leaders"]
    assert leaders["initial"] == D("3500000")
    assert leaders["signals"] == 8
    assert leaders["skips"] == {"no_reliable_vwap": 1}
    assert leaders["net"] < 0 and leaders["gross"] == 0
    assert leaders["metrics"]["n_trades"] == 7
    assert result["accounts"]["laggards"]["metrics"]["n_trades"] == 8
    assert result["prediction"]["common_days"] == 0
    assert result["prediction"]["paired"]["ic"]["value"] is None
    tape = json.loads(gzip.decompress((tmp_path / leaders["tape"]["file"]).read_bytes()))
    assert {t["symbol"] for t in tape} == {s for v in PEERS.values() for s in v[-2:]}


def test_relative_prediction_and_absolute_net_are_separate_decisions() -> None:
    metric = {"value": 0.1, "ci95": [0.01, 0.2]}
    leaders = {"buy_notional": 1000, "net": -1, "net_bp": metric, "daily_net": metric}
    row = {
        "prediction": {"paired": {"ic": metric, "excess": metric}},
        "accounts": {"leaders": leaders},
    }
    assert decision(row, row) == {"prediction": True, "profit": False, "adopt": False}
    leaders["net"] = 2
    assert all(decision(row, row).values())
    row["prediction"]["paired"]["ic"] = {"value": 0.01, "ci95": [-0.05, 0.07]}
    assert decision(row, row) == {"prediction": False, "profit": True, "adopt": False}
