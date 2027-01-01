"""Synthetic phase-1 boundary tests; no downloads, archives, model or orders."""

from dataclasses import replace

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from qtrade.data.research_training_panel import (
    Panel,
    candidates,
    labels,
    rights,
    rolling_folds,
    windows,
)
from scripts.build_ashare_training import _bounded, features, verify_returns


def fake() -> Panel:
    rng = np.random.default_rng(20220104)
    dates = pd.bdate_range("2021-01-04", "2024-12-31").strftime("%Y-%m-%d").tolist()
    codes = [f"sh.60{k:04d}" for k in range(30)]
    b = np.zeros((len(codes), len(dates), 9))
    close = (1 + rng.normal(0.0001, 0.01, b.shape[:2])).cumprod(axis=1) * 10
    opened = close * (1 + rng.normal(0, 0.005, close.shape))
    b[:, :, 0] = opened
    b[:, :, 1] = np.maximum(opened, close) * 1.02
    b[:, :, 2] = np.minimum(opened, close) * 0.98
    b[:, :, 3] = close
    b[:, :, 4] = np.roll(close, 1, axis=1)
    b[:, :, 5] = rng.integers(100, 10000, close.shape)
    b[:, :, 6] = b[:, :, 5] * (opened + close) / 2
    b[:, :, 7] = 1
    book = {
        code: [
            dict(
                notice=dates[0],
                effective=dates[1],
                change=dates[1],
                shares=10000 + j,
                listed=5000 + j,
            )
        ]
        for j, code in enumerate(codes)
    }
    cash, mult, bad, _ = rights(codes, dates, b, [])
    return Panel(codes, dates, b, book, cash, mult, bad, {})


def test_splits_whole_dates_maturity_and_uniqueness():
    calendar = fake().dates
    w = windows(calendar)
    assert w.signal.min() == "2022-01-03"
    assert (w.offset.diff().dropna() == 5).all()
    assert w[w.split == "train"].exit.max() < "2024"
    assert w[w.split == "validation"].signal.min() > "2024"
    assert (w[w.split == "bridge"].exit > "2024").all()
    assert len(w[w.split == "bridge"]) == 4
    assert w.refit_uniqueness.min() == 0.25
    for r in w.itertuples():
        assert calendar[r.offset + 1] == r.entry and calendar[r.offset + 21] == r.exit
    for _, g in w.groupby("cohort"):
        assert g.entry.tolist()[1:] == g.exit.tolist()[:-1]
    for f in rolling_folds(w):
        assert w[w.signal.isin(f["train"])].exit.max() < min(f["validation"])
        assert set(f["train"]).isdisjoint(f["purged"])
    with pytest.raises(ValueError):
        windows(calendar + ["2025-01-02"])


def test_future_changes_do_not_change_membership_or_x():
    p = fake()
    t = 350
    x, info = features(p, t)
    p.bars[:, t + 1 :] = np.nan
    p.anomalies[:, t + 1 :] = True
    p.multiplier[:, t + 1 :] = 12
    for c in p.codes:
        p.endings[c] = p.dates[t + 2]
        p.equity[c].append(
            dict(
                notice=p.dates[t],
                effective=p.dates[t - 1],
                change=p.dates[t - 1],
                shares=999999,
                listed=999,
            )
        )
    other, flags = features(p, t)
    pd.testing.assert_frame_equal(x, other, check_exact=True)
    assert info == flags
    assert labels(p, t, [0]).reason.item() == "delisted"
    p.bars[0, t, 8] = 1
    p.bars[1, t - 100, 7] = 0
    p.anomalies[2, t - 10] = True
    selected, _, counts = candidates(p, t)
    assert not {0, 1, 2}.intersection(selected)
    assert counts["ST_or_unknown"] == counts["short_or_halted"] == counts["unverified_reset"] == 1


def test_label_excludes_entry_dividend_includes_exit_and_compounds_shares():
    p = fake()
    i = 300
    p.bars[0, i + 1, 0] = 10
    p.bars[0, i + 21, 0] = 5
    p.cash[0, i + 1] = 9
    p.cash[0, i + 2] = 1
    p.multiplier[0, i + 2] = 2
    p.cash[0, i + 21] = 0.25
    p.bars[0, i + 5, 7] = 0
    p.bars[1, i + 21, 7] = 0
    p.bars[2, i + 1, 7] = 0
    p.anomalies[3, i + 10] = True
    p.bars[4, i + 12, 7] = np.nan
    p.bars[5, i + 21, 0] = p.bars[5, i + 21, 4] * 0.5
    ids = list(range(6))
    y = labels(p, i, ids)
    assert y.gross_return[0] == pytest.approx(0.15)
    assert y.path_halt[0]
    assert y.reason.tolist() == [
        "",
        "no_exit_open",
        "no_entry_open",
        "unverified_reset",
        "missing_path",
        "",
    ]
    assert y.gross_return.isna().sum() == 4 and y.exit_flag[5]
    assert verify_returns(p, i, ids, y) == 1
    p.bars[:, i + 22 :] = np.nan
    p.bars[:, i + 21, 3] = 999
    pd.testing.assert_frame_equal(y, labels(p, i, ids))
    with pytest.raises(ValueError):
        labels(p, len(p.dates) - 21, [0])


def test_ex_reference_and_notice_checks():
    p = fake()
    i = 500
    action = dict(
        code=p.codes[0],
        ex_date=p.dates[i],
        record_date=p.dates[i - 1],
        announcement_date=p.dates[i - 2],
        cash_per_share_before_tax=1,
        share_multiplier=1.5,
    )
    p.bars[0, i, 4] = (p.bars[0, i - 1, 3] - 1) / 1.5
    c, m, bad, _ = rights(p.codes, p.dates, p.bars, [action])
    assert c[0, i] == 1 and m[0, i] == 1.5 and not bad[0, i]
    assert rights(p.codes, p.dates, p.bars, [])[2][0, i]
    late = action | {"announcement_date": p.dates[i + 1]}
    assert rights(p.codes, p.dates, p.bars, [late])[2][0, i]
    past = replace(p, dates=p.dates[:i], bars=p.bars[:, :i])
    assert not rights(past.codes, past.dates, past.bars, [action])[2].any()


def test_mixed_archive_is_bounded_before_parsing_prices():
    dates = ["2020-12-31", "2021-01-04", "2024-12-31", "2025-01-02", "2026-01-05"]
    table = pa.table(dict(date=dates, close=["never", "10", "12", "never", "never"]))
    buf = pa.BufferOutputStream()
    pq.write_table(table, buf)
    block = _bounded(pq.ParquetFile(pa.BufferReader(buf.getvalue())))
    assert block["close"].to_pylist() == ["10", "12"]
