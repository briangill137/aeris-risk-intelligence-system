"""
NOAA/EPA air quality observations ingestion.
Uses configurable API base URL and key to fetch observations.
"""
from __future__ import annotations

import os
import time
from datetime import datetime, timezone
from typing import Dict, List, Optional

import requests

from core.cache import get_or_set

DEFAULT_TIMEOUT = 25
CACHE_TTL_SECONDS = 300
DEFAULT_BASE_URL = "https://www.airnowapi.org/aq/observation/box/current/"


def _api_key() -> Optional[str]:
    return os.getenv("NOAA_AIR_QUALITY_API_KEY") or os.getenv("AIRNOW_API_KEY")


def _base_url() -> str:
    return os.getenv("NOAA_AIR_QUALITY_BASE_URL", DEFAULT_BASE_URL).rstrip("/")


def _normalize(values: List[float]) -> List[float]:
    if not values:
        return []
    mx = max(values)
    if mx <= 0:
        return [0.0] * len(values)
    return [min(v / mx, 1.0) for v in values]


def fetch_air_quality(
    bbox: str = "-180,-90,180,90",
    max_records: int = 500,
) -> List[Dict]:
    def _load() -> List[Dict]:
        try:
            key = _api_key()
            if not key:
                return []
            params = {"format": "application/json", "API_KEY": key, "BBOX": bbox}
            payload = None
            for attempt in range(2):
                response = requests.get(_base_url(), params=params, timeout=DEFAULT_TIMEOUT)
                if response.status_code >= 400:
                    if attempt == 1:
                        return []
                    time.sleep(1.0)
                    continue
                payload = response.json()
                break
            if payload is None:
                return []
            values: List[float] = []
            parsed: List[Dict] = []
            for item in payload if isinstance(payload, list) else []:
                lat = item.get("Latitude")
                lon = item.get("Longitude")
                if lat is None or lon is None:
                    continue
                aqi = item.get("AQI")
                try:
                    aqi = float(aqi)
                except (TypeError, ValueError):
                    continue
                parsed.append(
                    {
                        "lat": float(lat),
                        "lon": float(lon),
                        "parameter": item.get("ParameterName", "aqi"),
                        "timestamp": item.get("DateObserved")
                        or datetime.now(timezone.utc).strftime("%Y-%m-%d"),
                        "value": aqi,
                    }
                )
                values.append(aqi)
            intensities = _normalize(values)
            events: List[Dict] = []
            for rec, intensity in zip(parsed, intensities):
                hazard_type = str(rec.get("parameter", "aqi")).lower()
                events.append(
                    {
                        "timestamp": rec["timestamp"],
                        "lat": rec["lat"],
                        "lon": rec["lon"],
                        "hazard_type": hazard_type,
                        "intensity": float(intensity),
                        "source": "NOAA Air Quality",
                        "meta": {"parameter": rec.get("parameter"), "raw_value": rec.get("value")},
                    }
                )
            return sorted(events, key=lambda e: e["intensity"], reverse=True)[:max_records]
        except Exception:
            return []

    return get_or_set("noaa_air_quality", CACHE_TTL_SECONDS, _load)


def credentials_configured() -> bool:
    return _api_key() is not None


__all__ = ["fetch_air_quality", "credentials_configured"]
