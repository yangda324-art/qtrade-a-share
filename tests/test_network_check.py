"""Network diagnostic tests."""
from __future__ import annotations

import requests

from qtrade.data import network_check as network_check_mod
from qtrade.data.network_check import run_network_check


class _Resp:
    def __init__(self, payload, *, status_code: int = 200, content: bytes = b"") -> None:
        self._payload = payload
        self.status_code = status_code
        self.content = content

    def raise_for_status(self):
        if self.status_code >= 400:
            raise requests.exceptions.HTTPError(response=self)

    def json(self):
        if isinstance(self._payload, Exception):
            raise self._payload
        return self._payload


class _Session:
    def __init__(self, responses) -> None:
        self.responses = list(responses)
        self.calls = []

    def get(self, url, *, params, headers, timeout):
        self.calls.append({"url": url, "params": params, "timeout": timeout})
        response = self.responses.pop(0)
        if isinstance(response, Exception):
            raise response
        return response


def _tencent_quote_response() -> _Resp:
    return _Resp({}, content=b'v_sz000001="51~PingAn~000001~10.45";')


def _tencent_kline_response() -> _Resp:
    return _Resp(
        {"data": {"sz000001": {"qfqday": [["2026-06-24", "10", "11", "12", "9", "1"]]}}}
    )


def test_network_check_passes_quote_and_kline(monkeypatch):
    monkeypatch.delenv("HTTP_PROXY", raising=False)
    monkeypatch.delenv("HTTPS_PROXY", raising=False)
    monkeypatch.delenv("ALL_PROXY", raising=False)
    session = _Session(
        [
            _Resp({"data": {"diff": [{"f12": "000001"}]}}),
            _tencent_quote_response(),
            _Resp({"data": {"klines": ["2026-06-24,10,11,12,9,1,100"]}}),
            _tencent_kline_response(),
        ]
    )

    report = run_network_check(symbol="000001", periods=["daily"], timeout_s=3, session=session)

    assert report.overall_status == "PASS"
    assert report.items[0].name == "代理环境"
    assert report.items[0].status == "PASS"
    assert report.items[2].name == "EastMoney 快照"
    assert report.items[2].status == "PASS"
    assert report.items[3].name == "Tencent 快照"
    assert report.items[4].name == "EastMoney K线 daily"
    assert report.items[4].status == "PASS"
    assert report.items[5].name == "Tencent K线 daily"
    assert session.calls[0]["params"]["secids"] == "0.000001"
    assert session.calls[1]["params"]["q"] == "sz000001"
    assert session.calls[2]["params"]["klt"] == "101"
    assert session.calls[2]["timeout"] == 3


def test_network_check_classifies_proxy_error(monkeypatch):
    monkeypatch.setenv("HTTPS_PROXY", "http://127.0.0.1:9999")
    session = _Session(
        [
            requests.exceptions.ProxyError("proxy down"),
            requests.exceptions.ProxyError("proxy down"),
            _Resp({"data": {"klines": ["2026-06-24,10,11,12,9,1,100"]}}),
            _tencent_kline_response(),
        ]
    )

    report = run_network_check(symbol="000001", periods=["daily"], session=session)

    assert report.overall_status == "FAIL"
    assert report.items[0].status == "WARN"
    assert report.items[2].category == "PROXY_ERROR"
    assert "代理连接失败" in report.items[2].detail


def test_network_check_classifies_empty_and_json_error(monkeypatch):
    monkeypatch.delenv("HTTP_PROXY", raising=False)
    monkeypatch.delenv("HTTPS_PROXY", raising=False)
    monkeypatch.delenv("ALL_PROXY", raising=False)
    session = _Session(
        [
            _Resp({"data": {"diff": []}}),
            _Resp({}, content=b""),
            _Resp(ValueError("not json")),
            _Resp(ValueError("not json")),
        ]
    )

    report = run_network_check(symbol="000001", periods=["daily"], session=session)

    assert report.overall_status == "FAIL"
    assert report.items[2].category == "EMPTY_RESPONSE"
    assert report.items[4].category == "JSON_ERROR"


def test_network_check_reports_configured_proxy_bypass(monkeypatch):
    monkeypatch.setattr(
        network_check_mod.urllib.request,
        "getproxies",
        lambda: {"http": "http://127.0.0.1:9910", "https": "http://127.0.0.1:9910"},
    )
    session = _Session(
        [
            _Resp({"data": {"diff": [{"f12": "000001"}]}}),
            _tencent_quote_response(),
            _Resp({"data": {"klines": ["2026-06-24,10,11,12,9,1,100"]}}),
            _tencent_kline_response(),
        ]
    )
    session.trust_env = False

    report = run_network_check(symbol="000001", periods=["daily"], session=session)

    proxy = report.items[0]
    assert proxy.status == "PASS"
    assert proxy.category == "PROXY_BYPASSED"
    assert proxy.data["detected_proxy_schemes"] == ["http", "https"]
    assert "127.0.0.1" not in proxy.detail


def test_network_check_warns_instead_of_failing_when_tencent_fallback_works(monkeypatch):
    monkeypatch.delenv("HTTP_PROXY", raising=False)
    monkeypatch.delenv("HTTPS_PROXY", raising=False)
    monkeypatch.delenv("ALL_PROXY", raising=False)
    session = _Session(
        [
            requests.exceptions.ConnectionError("eastmoney quote down"),
            _tencent_quote_response(),
            requests.exceptions.ConnectionError("eastmoney kline down"),
            _tencent_kline_response(),
        ]
    )

    report = run_network_check(symbol="000001", periods=["daily"], session=session)

    assert report.overall_status == "WARN"
    assert not report.failures
    assert report.items[2].status == "WARN"
    assert "腾讯备用源可用" in report.items[2].detail
    assert report.items[3].status == "PASS"
    assert report.items[4].status == "WARN"
    assert report.items[5].status == "PASS"
