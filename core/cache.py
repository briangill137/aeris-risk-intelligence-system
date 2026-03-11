"""
Simple in-memory cache with TTL for API throttling.
"""
from __future__ import annotations

from datetime import datetime, timezone, timedelta
from typing import Any, Callable, Dict, Optional, Tuple

_CACHE: Dict[str, Tuple[datetime, Any]] = {}


def get_cache(key: str, ttl_seconds: int) -> Optional[Any]:
    item = _CACHE.get(key)
    if not item:
        return None
    timestamp, value = item
    if datetime.now(timezone.utc) - timestamp > timedelta(seconds=ttl_seconds):
        _CACHE.pop(key, None)
        return None
    return value


def set_cache(key: str, value: Any) -> None:
    _CACHE[key] = (datetime.now(timezone.utc), value)


def get_or_set(key: str, ttl_seconds: int, fetch_fn: Callable[[], Any]) -> Any:
    cached = get_cache(key, ttl_seconds)
    if cached is not None:
        return cached
    value = fetch_fn()
    set_cache(key, value)
    return value


__all__ = ["get_cache", "set_cache", "get_or_set"]
