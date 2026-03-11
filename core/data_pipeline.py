"""
Centralized real-time data pipeline for AERIS.
Fetches Copernicus, NASA FIRMS, OpenAQ, and NOAA data, normalizes, and caches results.
"""
from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import xarray as xr

from data_sources import copernicus_api, nasa_fire_api, noaa_weather_api
from data_sources import nasa_firms, openaq, sentinel5p, noaa_air_quality
from ai_models.anomaly_classifier import classify_from_event
from analysis.hazard_index import compute_hazard_index
from core import redis_cache

CACHE_TTL_MINUTES = 5
DEFAULT_SHAPE = (100, 140)
DEFAULT_BOUNDS = (-130.0, -50.0, 140.0, 70.0)


def _now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _load_cache(cache_path: Path, allow_stale: bool = False) -> Optional[Dict]:
    if not cache_path.exists():
        return None
    try:
        payload = json.loads(cache_path.read_text())
        ts = payload.get("timestamp")
        if not ts:
            return None
        last = datetime.fromisoformat(ts.replace("Z", "+00:00"))
        if not allow_stale and datetime.now(timezone.utc) - last > timedelta(minutes=CACHE_TTL_MINUTES):
            return None
        return payload
    except Exception:
        return None


def _save_cache(cache_path: Path, payload: Dict) -> None:
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache_path.write_text(json.dumps(payload, indent=2))


def _normalize(arr: np.ndarray) -> np.ndarray:
    arr = np.nan_to_num(arr, nan=0.0)
    mn, mx = float(arr.min()), float(arr.max())
    if mx - mn < 1e-6:
        return np.zeros_like(arr)
    return (arr - mn) / (mx - mn)


def _attach_classification(events: List[Dict], wind: Dict) -> List[Dict]:
    enriched: List[Dict] = []
    for event in events:
        classification = classify_from_event(event, wind)
        event["classification"] = classification.get("classification")
        event["confidence"] = classification.get("confidence")
        event["ranked"] = classification.get("ranked")
        event["wind_direction"] = wind.get("wind_direction")
        event["wind_speed"] = wind.get("wind_speed")
        enriched.append(event)
    return enriched


def _satellite_status(name: str, count: int, configured: bool) -> Dict:
    return {
        "name": name,
        "count": count,
        "status": "OK" if configured and count > 0 else ("Configured" if configured else "Missing credentials"),
        "last_update": _now_iso(),
    }


def _grid_from_points(points: List[Dict], shape: Tuple[int, int], bounds: Tuple[float, float, float, float]) -> np.ndarray:
    grid = np.zeros(shape, dtype=float)
    lon_min, lat_min, lon_max, lat_max = bounds
    h, w = shape
    for item in points:
        lat = float(item.get("latitude", 0.0))
        lon = float(item.get("longitude", 0.0))
        i = int((lat - lat_min) / max(lat_max - lat_min, 1e-6) * (h - 1))
        j = int((lon - lon_min) / max(lon_max - lon_min, 1e-6) * (w - 1))
        if i < 0 or j < 0 or i >= h or j >= w:
            continue
        grid[i, j] += float(item.get("brightness", 1.0))
    return _normalize(grid)


def _load_copernicus_variable(path: Path, target: str) -> Optional[np.ndarray]:
    if not path or not path.exists():
        return None
    try:
        ds = xr.open_dataset(path)
        candidates = [v for v in ds.data_vars if target.lower() in v.lower()]
        if not candidates:
            candidates = list(ds.data_vars)
        if not candidates:
            return None
        var = ds[candidates[0]].values
        arr = np.array(var)
        if arr.ndim > 2:
            arr = arr[0]
        return _normalize(arr)
    except Exception:
        return None


def fetch_live_snapshot(data_dir: Path) -> Dict:
    cache_path = data_dir / "cache" / "live_snapshot.json"
    cached_redis = redis_cache.get_json("live_snapshot")
    if cached_redis:
        return cached_redis
    cached = _load_cache(cache_path)
    if cached:
        return cached
    stale_cache = _load_cache(cache_path, allow_stale=True)

    copernicus_dir = data_dir / "copernicus"
    fire_points = nasa_fire_api.fetch_fire_data() if nasa_fire_api.credentials_configured() else {"modis": [], "viirs": []}

    no2_meta = copernicus_api.fetch_no2_data(copernicus_dir) if copernicus_api.credentials_configured() else {}
    so2_meta = copernicus_api.fetch_so2_data(copernicus_dir) if copernicus_api.credentials_configured() else {}
    o3_meta = copernicus_api.fetch_ozone_data(copernicus_dir) if copernicus_api.credentials_configured() else {}

    no2_path = no2_meta.get("path") if isinstance(no2_meta, dict) else None
    so2_path = so2_meta.get("path") if isinstance(so2_meta, dict) else None
    o3_path = o3_meta.get("path") if isinstance(o3_meta, dict) else None

    no2 = _load_copernicus_variable(Path(no2_path), "no2") if no2_path else None
    so2 = _load_copernicus_variable(Path(so2_path), "so2") if so2_path else None
    o3 = _load_copernicus_variable(Path(o3_path), "o3") if o3_path else None

    if no2 is None:
        no2 = np.zeros(DEFAULT_SHAPE)
    if so2 is None:
        so2 = np.zeros(DEFAULT_SHAPE)
    if o3 is None:
        o3 = np.zeros(DEFAULT_SHAPE)

    modis = fire_points.get("modis", [])
    viirs = fire_points.get("viirs", [])
    fire_grid = _grid_from_points(modis + viirs, DEFAULT_SHAPE, DEFAULT_BOUNDS) if (modis or viirs) else np.zeros(DEFAULT_SHAPE)

    wind = noaa_weather_api.fetch_wind_data(0.0, 0.0)
    weather = noaa_weather_api.fetch_weather_conditions(0.0, 0.0)

    hazard_index = compute_hazard_index(no2, so2, np.zeros_like(no2), np.zeros_like(no2), fire_grid)

    events: List[Dict] = []
    if sentinel5p.credentials_configured():
        events.extend(sentinel5p.fetch_no2_events(copernicus_dir))
        events.extend(sentinel5p.fetch_so2_events(copernicus_dir))
        events.extend(sentinel5p.fetch_o3_events(copernicus_dir))
    if nasa_firms.credentials_configured():
        events.extend(nasa_firms.fetch_fire_events())
    if openaq.credentials_configured():
        events.extend(openaq.fetch_measurements(parameters=["no2", "so2", "o3", "pm25", "pm10"]))
    if noaa_air_quality.credentials_configured():
        events.extend(noaa_air_quality.fetch_air_quality())

    events = _attach_classification(events, wind)

    satellite_status = [
        _satellite_status("Sentinel-5P", sum(1 for e in events if e.get("source") == "Sentinel-5P"), sentinel5p.credentials_configured()),
        _satellite_status("NASA FIRMS", sum(1 for e in events if e.get("source") == "NASA FIRMS"), nasa_firms.credentials_configured()),
        _satellite_status("OpenAQ", sum(1 for e in events if e.get("source") == "OpenAQ"), openaq.credentials_configured()),
        _satellite_status("NOAA Air Quality", sum(1 for e in events if e.get("source") == "NOAA Air Quality"), noaa_air_quality.credentials_configured()),
    ]

    payload = {
        "timestamp": _now_iso(),
        "no2": no2.tolist(),
        "so2": so2.tolist(),
        "o3": o3.tolist(),
        "smoke": fire_grid.tolist(),
        "wind": wind,
        "weather": weather,
        "fire_points": modis + viirs,
        "hazard_index": hazard_index.tolist(),
        "hazard_events": events,
        "satellite_status": satellite_status,
        "stale": False,
        "has_live": False,
        "meta": {
            "copernicus": {"no2": no2_meta, "so2": so2_meta, "o3": o3_meta},
            "firms": {"modis": len(modis), "viirs": len(viirs)},
        },
    }
    has_live = bool(events) or bool(modis or viirs) or bool(no2_path or so2_path or o3_path)
    payload["has_live"] = has_live
    if not has_live and stale_cache:
        stale_cache["stale"] = True
        stale_cache["has_live"] = False
        return stale_cache
    _save_cache(cache_path, payload)
    redis_cache.set_json("live_snapshot", payload, CACHE_TTL_MINUTES * 60)
    return payload


__all__ = ["fetch_live_snapshot"]
