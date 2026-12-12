"""数据层：行情/财报/新闻的统一入口。"""
from typing import TYPE_CHECKING, Any

from qtrade.data.schema import Bar, NewsItem, normalize_symbol

if TYPE_CHECKING:
    from qtrade.data.loader import DataLoader, get_loader

__all__ = ["Bar", "NewsItem", "DataLoader", "get_loader", "normalize_symbol"]


def __getattr__(name: str) -> Any:
    """Keep schema/audit imports independent of network and logging setup."""
    if name in {"DataLoader", "get_loader"}:
        from qtrade.data import loader

        return getattr(loader, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
