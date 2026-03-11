"""
OpenAQ global air quality measurements ingestion.
Normalizes measurements into a unified hazard event schema.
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


def _base_url() -> str:
    return os.getenv("OPENAQ_BASE_URL", "https://api.openaq.org/v3").rstrip("/")


def _endpoint() -> str:
    return os.getenv("OPENAQ_ENDPOINT", "measurements").strip("/")


def _api_key() -> Optional[str]:
    return os.getenv("OPENAQ_API_KEY")


def _headers() -> Dict[str, str]:
    key = _api_key()
    headers = {"User-Agent": "AERIS/1.0"}
    if key:
        headers["X-API-Key"] = key
    return headers


def _parse_results(payload: Dict) -> List[Dict]:
    if "results" in payload:
        return payload["results"]
    if "data" in payload:
        return payload["data"]
    return []


def _normalize(values: List[float]) -> List[float]:
    if not values:
        return []
    mx = max(values)
    if mx <= 0:
        return [0.0] * len(values)
    return [min(v / mx, 1.0) for v in values]


def fetch_measurements(
    bbox: str = "-180,-90,180,90",
    limit: int = 200,
    parameters: Optional[List[str]] = None,
) -> List[Dict]:
    def _load() -> List[Dict]:
        try:
            url = f"{_base_url()}/{_endpoint()}"
            params: Dict[str, str] = {"limit": str(limit)}
            if bbox:
                params["bbox"] = bbox
            if parameters:
                params["parameter"] = ",".join(parameters)
            payload = None
            for attempt in range(2):
                response = requests.get(url, params=params, headers=_headers(), timeout=DEFAULT_TIMEOUT)
                if response.status_code >= 400:
                    if attempt == 1:
                        return []
                    time.sleep(1.0)
                    continue
                payload = response.json()
                break
            if payload is None:
                return []
            results = _parse_results(payload)
            values: List[float] = []
            parsed: List[Dict] = []
            for item in results:
                coords = item.get("coordinates") or {}
                lat = coords.get("latitude") or coords.get("lat") or item.get("latitude")
                lon = coords.get("longitude") or coords.get("lon") or item.get("longitude")
                if lat is None or lon is None:
                    continue
                value = item.get("value")
                if value is None:
                    continue
                try:
                    value = float(value)
                except ValueError:
                    continue
                parsed.append(
                    {
                        "lat": float(lat),
                        "lon": float(lon),
                        "parameter": item.get("parameter") or item.get("parameterId") or "unknown",
                        "timestamp": item.get("datetime")
                        or item.get("date", {}).get("utc")
                        or datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                        "value": value,
                        "source": item.get("sourceName") or "OpenAQ",
                    }
                )
                values.append(value)
            intensities = _normalize(values)
            events: List[Dict] = []
            for rec, intensity in zip(parsed, intensities):
                hazard_type = str(rec.get("parameter", "unknown")).lower()
                events.append(
                    {
                        "timestamp": rec["timestamp"],
                        "lat": rec["lat"],
                        "lon": rec["lon"],
                        "hazard_type": hazard_type,
                        "intensity": float(intensity),
                        "source": "OpenAQ",
                        "meta": {"parameter": rec.get("parameter"), "raw_value": rec.get("value")},
                    }
                )
            return events
        except Exception:
            return []

    return get_or_set("openaq_measurements", CACHE_TTL_SECONDS, _load)


def credentials_configured() -> bool:
    return _api_key() is not None


__all__ = ["fetch_measurements", "credentials_configured"]
