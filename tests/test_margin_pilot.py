import json

import pytest

from qtrade.data.research_margin_pilot import SZ_HEADER, shanghai, shenzhen_rows
from scripts.audit_margin_pilot import compare, source
from scripts.probe_margin_history import DATES, endpoint, fetch


def test_no_unapproved_requests(tmp_path):
    assert len(DATES) == 8
    with pytest.raises(ValueError, match="Outside"):
        fetch("sh", "2024-09-12", tmp_path)
    with pytest.raises(ValueError, match="Outside"):
        endpoint("other", DATES[0])
    assert not list(tmp_path.glob("*.start.json"))


def test_sse_uses_identity_date_and_pagination():
    doc = dict(
        detailsDate="20210527",
        tabType="mxtype",
        pageHelp=dict(pageCount=1, pageNo=1, pageSize=2000, total=1),
        actionErrors=[],
        fieldErrors={},
        result=[dict(opDate="20210527", rqyl=0, rqmcl=12, stockCode="600000")],
    )

    def read():
        return shanghai(DATES[0], json.dumps(doc).encode())[0]

    assert read() == {"sh.600000": 0}
    doc["pageHelp"]["pageCount"] = 2
    with pytest.raises(ValueError):
        read()
    doc["pageHelp"]["pageCount"] = 1
    doc["result"][0]["opDate"] = "20210603"
    with pytest.raises(ValueError):
        read()


def test_szse_cross_checks_date_count_and_units():
    m = dict(
        recordcount=1,
        name="融资融券交易明细",
        catalogid="1837_xxpl",
        tabkey="tab2",
        pageno=1,
        pagesize=20,
        pagecount=1,
        cols={"jrrjyl": "融券余量<br>(万股/万份)"},
        subname=DATES[0],
    )
    doc = [dict(metadata=m, error=None, data=[dict(zqdm="000001", jrrjyl="12.34")])]
    row = ["000001", "a", "0", "0", "9", "123,456", "1", "1"]

    def read():
        return shenzhen_rows(DATES[0], [SZ_HEADER, row], json.dumps(doc).encode())[0]

    assert read() == {"sz.000001": 123456}
    m["subname"] = DATES[1]
    with pytest.raises(ValueError):
        read()
    m["subname"] = DATES[0]
    row[5] = "123,600"
    with pytest.raises(ValueError, match="disagree"):
        read()
    row[5] = "--"
    with pytest.raises(ValueError, match="quantity"):
        read()


def test_missing_and_share_events_not_zeros():
    old = {"sh.1": 0, "sh.2": 0, "sh.3": 3, "sh.4": 1, "sh.5": 3}
    new = {"sh.1": 0, "sh.2": 2, "sh.3": 1, "sh.5": 6, "sh.6": 0}
    pool = dict.fromkeys([f"sh.{i}" for i in range(1, 8)])
    result = compare(pool, old, new, {"sh.5": "share_unit_change"})
    n = result["total"]
    assert n["only_new"] == n["only_old"] == n["neither"] == n["blocked"] == 1
    assert n["both"] == 4 and n["comparable"] == 3
    assert n["up"] == n["down"] == n["zero_both"] == 1
    assert [r["delta"] for r in result["rows"]] == [0, 2, -2, None, None, None, None]


def test_all_three_minima_are_required():
    pool = {f"sh.{i}": 1 for i in range(50)} | {f"sz.{i}": 1 for i in range(10)}
    new = pool | {f"sh.{i}": 0 for i in range(20)}
    assert compare(pool, pool, new, {})["passed"]
    assert not compare(pool, pool, new | {"sh.1": 1}, {})["passed"]
    assert not compare(pool, pool, new, {"sh.45": "halt"})["passed"]
    shifted = pool | {"sh.99": 1}
    assert not compare(shifted, shifted, new | {"sh.99": 1}, {"sz.1": "halt"})["passed"]


def test_wrong_fingerprint_fails_closed(tmp_path):
    url, params, _ = endpoint("sh", DATES[0])
    base = tmp_path / ("01-sh-" + DATES[0])
    base.with_suffix(".raw").write_bytes(b"a")
    meta = dict(
        kind="sh",
        day=DATES[0],
        url=url,
        params=params,
        status=200,
        error=None,
        bytes=1,
        sha256="bad",
    )
    base.with_suffix(".result.json").write_text(json.dumps(meta))
    with pytest.raises(ValueError, match="provenance"):
        source("sh", DATES[0], tmp_path)
