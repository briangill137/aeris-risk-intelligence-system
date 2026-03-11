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


def fetch_fire_events(
    bbox: str = "-180,-90,180,90",
    days: int = 1,
    max_records: int = 500,
) -> List[Dict]:
    def _load() -> List[Dict]:
        try:
            modis = _fetch_csv("MODIS_NRT", bbox, days)
            viirs = _fetch_csv("VIIRS_SNPP_NRT", bbox, days)
            records = modis + viirs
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


__all__ = ["fetch_fire_events", "credentials_configured"]
