"""
NASA FIRMS wildfire and thermal anomaly ingestion.
Normalizes detections into a unified hazard event schema.
"""
from __future__ import annotations

import csv
import os
from io import StringIO
from typing import Dict, List, Optional

import requests

from core.cache import get_or_set

BASE_URL = "https://firms.modaps.eosdis.nasa.gov/api/area/csv"
DEFAULT_TIMEOUT = 25
CACHE_TTL_SECONDS = 300


def _api_key() -> Optional[str]:
    return os.getenv("NASA_FIRMS_API_KEY")


def _fetch_csv(product: str, bbox: str, days: int) -> List[Dict]:
    key = _api_key()
    if not key:
        return []
    url = f"{BASE_URL}/{key}/{product}/{bbox}/{days}"
    response = requests.get(url, timeout=DEFAULT_TIMEOUT)
    response.raise_for_status()
    reader = csv.DictReader(StringIO(response.text))
    return list(reader)


def _normalize_intensity(values: List[float]) -> List[float]:
    if not values:
        return []
    mx = max(values)
    if mx <= 0:
        return [0.0] * len(values)
    return [min(v / mx, 1.0) for v in values]


def _products() -> List[str]:
    env = os.getenv("FIRMS_PRODUCTS")
    if env:
        return [p.strip() for p in env.split(",") if p.strip()]
    return ["MODIS_NRT", "VIIRS_SNPP_NRT", "VIIRS_NOAA20_NRT"]


def fetch_fire_events(
    bbox: str = "-180,-90,180,90",
    days: int = 1,
    max_records: int = 500,
) -> List[Dict]:
    def _load() -> List[Dict]:
        try:
            days_override = int(os.getenv("FIRMS_DAYS", str(days)))
            records: List[Dict] = []
            for product in _products():
                records.extend(_fetch_csv(product, bbox, days_override))
            if not records and days_override < 3:
                for product in _products():
                    records.extend(_fetch_csv(product, bbox, 3))
            brightness_vals: List[float] = []
            parsed: List[Dict] = []
            for row in records:
                try:
                    brightness = float(row.get("brightness", 0.0))
                    lat = float(row.get("latitude", 0.0))
                    lon = float(row.get("longitude", 0.0))
                except ValueError:
                    continue
                parsed.append(
                    {
                        "latitude": lat,
                        "longitude": lon,
                        "brightness": brightness,
                        "confidence": row.get("confidence", ""),
                        "timestamp": f"{row.get('acq_date','')} {row.get('acq_time','')}",
                    }
                )
                brightness_vals.append(brightness)
            intensities = _normalize_intensity(brightness_vals)
            events: List[Dict] = []
            for rec, intensity in zip(parsed, intensities):
                events.append(
                    {
                        "timestamp": rec["timestamp"].strip(),
                        "lat": rec["latitude"],
                        "lon": rec["longitude"],
                        "hazard_type": "wildfire",
                        "intensity": float(intensity),
                        "source": "NASA FIRMS",
                        "meta": {"confidence": rec.get("confidence")},
                    }
                )
            events = sorted(events, key=lambda e: e["intensity"], reverse=True)[:max_records]
            return events
        except Exception:
            return []

    return get_or_set("nasa_firms_events", CACHE_TTL_SECONDS, _load)


def credentials_configured() -> bool:
    return _api_key() is not None


def debug_status(bbox: str = "-180,-90,180,90", days: int = 1) -> Dict:
    key = _api_key()
    if not key:
        return {"ok": False, "error": "missing key"}
    url = f"{BASE_URL}/{key}/MODIS_NRT/{bbox}/{days}"
    try:
        response = requests.get(url, timeout=DEFAULT_TIMEOUT)
        return {
            "ok": response.status_code < 400,
            "status_code": response.status_code,
            "url": response.url,
        }
    except Exception as exc:
        return {"ok": False, "error": str(exc)}


__all__ = ["fetch_fire_events", "credentials_configured", "debug_status"]
