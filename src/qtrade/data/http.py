"""Market-data HTTP transport policy.

Only market-data requests use this policy. LLM, broker, GitHub, and other HTTP
clients keep their own proxy behavior.
"""
from __future__ import annotations

import os
import threading
from collections.abc import Iterator
from contextlib import contextmanager

import requests

from qtrade.core.config import get_settings

EASTMONEY_HOSTS: tuple[str, ...] = (
    "push2.eastmoney.com",
    "push2his.eastmoney.com",
)

_NO_PROXY_KEYS = ("NO_PROXY", "no_proxy")
_NO_PROXY_LOCK = threading.RLock()


def create_market_data_session() -> requests.Session:
    """Create a requests session using the configured market-data proxy policy."""
    session = requests.Session()
    session.trust_env = get_settings().market_data.trust_env_proxy
    return session


@contextmanager
def akshare_market_data_environment() -> Iterator[None]:
    """Temporarily bypass proxies for EastMoney calls made inside AkShare.

    AkShare uses module-level ``requests.get`` calls and does not accept a
    caller-owned Session. Restricting ``NO_PROXY`` to the two EastMoney hosts
    keeps the bypass local in scope and leaves all unrelated HTTP traffic alone.
    """
    if get_settings().market_data.trust_env_proxy:
        yield
        return

    with _NO_PROXY_LOCK:
        original = {key: os.environ.get(key) for key in _NO_PROXY_KEYS}
        existing = _no_proxy_entries(original.values())
        merged = ",".join([*existing, *(host for host in EASTMONEY_HOSTS if host not in existing)])
        for key in _NO_PROXY_KEYS:
            os.environ[key] = merged
        try:
            yield
        finally:
            for key, value in original.items():
                if value is None:
                    os.environ.pop(key, None)
                else:
                    os.environ[key] = value


def _no_proxy_entries(values) -> list[str]:
    entries: list[str] = []
    for value in values:
        for raw in str(value or "").split(","):
            item = raw.strip()
            if item and item not in entries:
                entries.append(item)
    return entries
