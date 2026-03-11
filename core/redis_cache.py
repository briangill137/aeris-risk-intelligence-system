"""
Optional Redis cache for multi-process deployments.
"""
from __future__ import annotations

import json
import os
from typing import Any, Dict, Optional


def _client():
    url = os.getenv("REDIS_URL")
    if not url:
        return None
    try:
        import redis  # type: ignore

        return redis.Redis.from_url(url, decode_responses=True)
    except Exception:
        return None


def get_json(key: str) -> Optional[Dict[str, Any]]:
    client = _client()
    if client is None:
        return None
    try:
        payload = client.get(key)
        if not payload:
            return None
        return json.loads(payload)
    except Exception:
        return None


def set_json(key: str, payload: Dict[str, Any], ttl_seconds: int) -> None:
    client = _client()
    if client is None:
        return
    try:
        client.setex(key, ttl_seconds, json.dumps(payload))
    except Exception:
        return


def redis_configured() -> bool:
    return _client() is not None


__all__ = ["get_json", "set_json", "redis_configured"]
