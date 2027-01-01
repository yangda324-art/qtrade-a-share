"""Local fixtures only; no live downloads or historical replays."""

import pytest

from scripts import collect_fixed_supplement as supplement
from scripts import replay_fixed_holdout as replay
from scripts.score_fixed_holdout import annual_clock


@pytest.mark.parametrize(
    "count,prior,offset,intervals", [(242, 484, 1, 11), (243, 726, 4, 11), (178, 969, 1, 8)]
)
def test_original_grid_with_terminal_retry_window(count, prior, offset, intervals):
    grid = annual_clock(count, prior)
    assert grid == list(range(offset, offset + 20 * intervals + 1, 20))
    assert (prior + grid[0]) % 5 == 0
    assert grid[-1] + 6 < count <= grid[-1] + 26
    with pytest.raises(ValueError):
        annual_clock(26, 0)


def test_supplement_covers_boundary_without_double_counting():
    e = dict(END_DATE="2025-12-01", NOTICE_DATE="2025-12-01")
    assert supplement.valid("late", e)
    assert not supplement.valid("equity", e)
    e["END_DATE"] = "2025-12-02"
    assert supplement.valid("equity", e)
    assert not supplement.valid("late", e)
    e["NOTICE_DATE"] = "2026-09-25"
    assert not supplement.valid("equity", e)
    assert supplement.valid("actions", dict(EX_DIVIDEND_DATE="2026-09-24"))
    assert not supplement.valid("actions", dict(EX_DIVIDEND_DATE="2026-09-25"))


def test_isolated_ytd_limit_rule_and_end_date():
    replay.launch(
        [
            "-c",
            """
from decimal import Decimal as D
from qtrade.risk.research_rules import limit_fraction as limit
from qtrade.execution.historical_account import historical_fee
for c in ("sz.000001","sh.600000"):
    assert limit(c,"2026-07-03",True)==D(".05")
    assert limit(c,"2026-07-06",True)==D(".1")
    assert limit(c,"2025-02-05",False)==D(".1")
assert limit("sh.688001","2026-09-24",True)==D(".2")
for func,args in [(limit,("sz.000001","2026-09-25",False)),
                  (historical_fee,("2026-09-25",D(1000),"buy"))]:
    try:
        func(*args)
    except ValueError:
        pass
    else:
        raise AssertionError("Out-of-scope day")
""",
        ]
    )
