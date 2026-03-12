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
    return os.getenv("OPENAQ_ENDPOINT", "locations").strip("/")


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


def _fetch_parameters() -> List[Dict]:
    url = f"{_base_url()}/parameters"
    try:
        response = requests.get(url, params={"limit": "200"}, headers=_headers(), timeout=DEFAULT_TIMEOUT)
        if response.status_code >= 400:
            return []
        payload = response.json()
        return _parse_results(payload)
    except Exception:
        return []


def _parameter_id_map() -> Dict[str, int]:
    mapping: Dict[str, int] = {}
    for param in _fetch_parameters():
        name = str(param.get("name") or param.get("code") or "").lower()
        if not name:
            continue
        param_id = param.get("id")
        if param_id is None:
            continue
        mapping[name] = int(param_id)
    return mapping


def _fetch_latest_for_parameter(param_id: int, bbox: str, limit: int) -> List[Dict]:
    url = f"{_base_url()}/parameters/{param_id}/latest"
    params: Dict[str, str] = {"limit": str(limit)}
    if bbox:
        params["bbox"] = bbox
    payload = None
    for attempt in range(2):
        response = requests.get(url, params=params, headers=_headers(), timeout=DEFAULT_TIMEOUT)
        if response.status_code >= 400:
            if response.status_code == 422 and "bbox" in params:
                params.pop("bbox", None)
                continue
            if attempt == 1:
                return []
            time.sleep(1.0)
            continue
        payload = response.json()
        break
    if payload is None:
        return []
    return _parse_results(payload)


def fetch_measurements(
    bbox: str = "-180,-90,180,90",
    limit: int = 200,
    parameters: Optional[List[str]] = None,
) -> List[Dict]:
    def _load() -> List[Dict]:
        try:
            param_map = _parameter_id_map()
            wanted = [p.lower() for p in (parameters or []) if p]
            param_ids = [param_map[p] for p in wanted if p in param_map]
            if not param_ids:
                return []
            all_events: List[Dict] = []
            for param_id in param_ids:
                results = _fetch_latest_for_parameter(param_id, bbox, limit)
                if not results:
                    continue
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
                            "timestamp": item.get("datetime", {}).get("utc")
                            if isinstance(item.get("datetime"), dict)
                            else item.get("datetime")
                            or datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                            "value": value,
                            "parameter_id": param_id,
                        }
                    )
                    values.append(value)
                intensities = _normalize(values)
                for rec, intensity in zip(parsed, intensities):
                    hazard_type = next(
                        (name for name, pid in param_map.items() if pid == rec["parameter_id"]),
                        "aq",
                    )
                    all_events.append(
                        {
                            "timestamp": rec["timestamp"],
                            "lat": rec["lat"],
                            "lon": rec["lon"],
                            "hazard_type": hazard_type,
                            "intensity": float(intensity),
                            "source": "OpenAQ",
                            "meta": {"parameter_id": rec.get("parameter_id"), "raw_value": rec.get("value")},
                        }
                    )
            return all_events
        except Exception:
            return []

    return get_or_set("openaq_measurements", CACHE_TTL_SECONDS, _load)


def credentials_configured() -> bool:
    return _api_key() is not None


def debug_status() -> Dict:
    key = _api_key()
    if not key:
        return {"ok": False, "error": "missing key"}
    url = f"{_base_url()}/locations"
    try:
        response = requests.get(url, params={"limit": "1"}, headers=_headers(), timeout=DEFAULT_TIMEOUT)
        return {
            "ok": response.status_code < 400,
            "status_code": response.status_code,
            "url": response.url,
        }
    except Exception as exc:
        return {"ok": False, "error": str(exc)}


__all__ = ["fetch_measurements", "credentials_configured", "debug_status"]
