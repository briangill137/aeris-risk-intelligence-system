"""
Sentinel-5P (TROPOMI) ingestion via Copernicus Data Space.
Extracts NO2/SO2/O3 data and normalizes to unified hazard events.
"""
from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import xarray as xr

from core.cache import get_or_set
from data_sources import copernicus_api

CACHE_TTL_SECONDS = 300
DEFAULT_BOUNDS = (-180.0, -90.0, 180.0, 90.0)


def _normalize(arr: np.ndarray) -> np.ndarray:
    arr = np.nan_to_num(arr, nan=0.0)
    mn, mx = float(arr.min()), float(arr.max())
    if mx - mn < 1e-6:
        return np.zeros_like(arr)
    return (arr - mn) / (mx - mn)


def _find_coord(ds: xr.Dataset, names: List[str]) -> Optional[np.ndarray]:
    for name in names:
        if name in ds:
            return ds[name].values
        if name in ds.coords:
            return ds.coords[name].values
    return None


def _extract_variable(ds: xr.Dataset, key: str) -> Optional[np.ndarray]:
    candidates = [v for v in ds.data_vars if key.lower() in v.lower()]
    if not candidates:
        candidates = list(ds.data_vars)
    if not candidates:
        return None
    arr = ds[candidates[0]].values
    if arr.ndim > 2:
        arr = arr[0]
    return np.array(arr)


def _sample_events(lat: np.ndarray, lon: np.ndarray, values: np.ndarray, timestamp: str, hazard_type: str, max_points: int) -> List[Dict]:
    values = _normalize(values)
    flat = values.ravel()
    if flat.size == 0:
        return []
    top_idx = np.argpartition(flat, -max_points)[-max_points:]
    if lat.ndim == 1 and lon.ndim == 1:
        lon_mesh, lat_mesh = np.meshgrid(lon, lat)
        lats = lat_mesh.ravel()
        lons = lon_mesh.ravel()
    else:
        lats = lat.ravel()
        lons = lon.ravel()
    events: List[Dict] = []
    for idx in top_idx:
        if idx >= len(lats) or idx >= len(lons):
            continue
        events.append(
            {
                "timestamp": timestamp,
                "lat": float(lats[idx]),
                "lon": float(lons[idx]),
                "hazard_type": hazard_type,
                "intensity": float(flat[idx]),
                "source": "Sentinel-5P",
            }
        )
    return sorted(events, key=lambda e: e["intensity"], reverse=True)


def _events_from_product(meta: Dict, key: str, max_points: int = 300) -> List[Dict]:
    path = meta.get("path") if meta else None
    if not path:
        return []
    file_path = Path(path)
    if not file_path.exists():
        return []
    try:
        ds = xr.open_dataset(file_path)
        values = _extract_variable(ds, key)
        if values is None:
            return []
        lat = _find_coord(ds, ["latitude", "lat"])
        lon = _find_coord(ds, ["longitude", "lon"])
        if lat is None or lon is None:
            h, w = values.shape
            lat = np.linspace(DEFAULT_BOUNDS[1], DEFAULT_BOUNDS[3], h).reshape(-1, 1).repeat(w, axis=1)
            lon = np.linspace(DEFAULT_BOUNDS[0], DEFAULT_BOUNDS[2], w).reshape(1, -1).repeat(h, axis=0)
        timestamp = meta.get("timestamp") or ""
        return _sample_events(lat, lon, values, timestamp, key.lower(), max_points)
    except Exception:
        return []


def fetch_no2_events(out_dir: Path, max_points: int = 300) -> List[Dict]:
    def _load() -> List[Dict]:
        meta = copernicus_api.fetch_no2_data(out_dir)
        return _events_from_product(meta, "no2", max_points=max_points)

    return get_or_set("sentinel_no2_events", CACHE_TTL_SECONDS, _load)


def fetch_so2_events(out_dir: Path, max_points: int = 300) -> List[Dict]:
    def _load() -> List[Dict]:
        meta = copernicus_api.fetch_so2_data(out_dir)
        return _events_from_product(meta, "so2", max_points=max_points)

    return get_or_set("sentinel_so2_events", CACHE_TTL_SECONDS, _load)


def fetch_o3_events(out_dir: Path, max_points: int = 300) -> List[Dict]:
    def _load() -> List[Dict]:
        meta = copernicus_api.fetch_ozone_data(out_dir)
        return _events_from_product(meta, "o3", max_points=max_points)

    return get_or_set("sentinel_o3_events", CACHE_TTL_SECONDS, _load)


def credentials_configured() -> bool:
    return copernicus_api.credentials_configured()


__all__ = [
    "fetch_no2_events",
    "fetch_so2_events",
    "fetch_o3_events",
    "credentials_configured",
]
