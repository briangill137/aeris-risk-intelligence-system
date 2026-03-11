"""
NASA FIRMS wildfire detection API integration.
Requires NASA_FIRMS_API_KEY environment variable.
"""
from __future__ import annotations

import csv
import os
import time
from io import StringIO
from typing import Dict, List, Optional

import requests

BASE_URL = "https://firms.modaps.eosdis.nasa.gov/api/area/csv"
DEFAULT_TIMEOUT = 25


def _api_key() -> Optional[str]:
    return os.getenv("NASA_FIRMS_API_KEY")


def _fetch_firms(product: str, bbox: str = "-180,-90,180,90", days: int = 1) -> List[Dict]:
    key = _api_key()
    if not key:
        return []
    url = f"{BASE_URL}/{key}/{product}/{bbox}/{days}"
    for attempt in range(2):
        try:
            response = requests.get(url, timeout=DEFAULT_TIMEOUT)
            response.raise_for_status()
            text = response.text
            break
        except Exception:
            if attempt == 1:
                return []
            time.sleep(1.0)
    reader = csv.DictReader(StringIO(text))
    records = []
    for row in reader:
        try:
            records.append(
                {
                    "latitude": float(row.get("latitude", 0.0)),
                    "longitude": float(row.get("longitude", 0.0)),
                    "brightness": float(row.get("brightness", 0.0)),
                    "confidence": row.get("confidence", ""),
                    "acq_date": row.get("acq_date", ""),
                    "acq_time": row.get("acq_time", ""),
                }
            )
        except ValueError:
            continue
    return records


def fetch_modis_fire_data() -> List[Dict]:
    return _fetch_firms("MODIS_NRT")


def fetch_viirs_fire_data() -> List[Dict]:
    return _fetch_firms("VIIRS_SNPP_NRT")


def fetch_fire_data() -> Dict[str, List[Dict]]:
    return {
        "modis": fetch_modis_fire_data(),
        "viirs": fetch_viirs_fire_data(),
    }


def credentials_configured() -> bool:
    return _api_key() is not None


__all__ = [
    "fetch_modis_fire_data",
    "fetch_viirs_fire_data",
    "fetch_fire_data",
    "credentials_configured",
]
