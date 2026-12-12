from __future__ import annotations

import os

from qtrade.core import config as config_mod
from qtrade.data.http import (
    EASTMONEY_HOSTS,
    akshare_market_data_environment,
    create_market_data_session,
)


def test_market_data_session_bypasses_environment_proxy_by_default():
    session = create_market_data_session()

    assert session.trust_env is False


def test_market_data_session_can_explicitly_use_environment_proxy(monkeypatch):
    monkeypatch.setenv("QTRADE_MARKET_DATA__TRUST_ENV_PROXY", "true")
    config_mod.get_settings.cache_clear()

    session = create_market_data_session()

    assert session.trust_env is True


def test_akshare_proxy_bypass_is_scoped_and_preserves_existing_values(monkeypatch):
    monkeypatch.setenv("NO_PROXY", "localhost")
    monkeypatch.delenv("no_proxy", raising=False)

    with akshare_market_data_environment():
        upper = os.environ["NO_PROXY"].split(",")
        lower = os.environ["no_proxy"].split(",")
        assert upper == lower
        assert "localhost" in upper
        assert all(host in upper for host in EASTMONEY_HOSTS)

    assert os.environ["NO_PROXY"] == "localhost"
    assert "no_proxy" not in os.environ


def test_akshare_proxy_environment_is_unchanged_when_proxy_is_enabled(monkeypatch):
    monkeypatch.setenv("QTRADE_MARKET_DATA__TRUST_ENV_PROXY", "true")
    monkeypatch.setenv("NO_PROXY", "localhost")
    monkeypatch.delenv("no_proxy", raising=False)
    config_mod.get_settings.cache_clear()

    with akshare_market_data_environment():
        assert os.environ["NO_PROXY"] == "localhost"
        assert "no_proxy" not in os.environ
