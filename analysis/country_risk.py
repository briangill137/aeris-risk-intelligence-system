"""
Country-level hazard intelligence utilities.
Uses GeoJSON boundaries if available; falls back to bounding boxes.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

from analysis.hazard_index import classify_score

DEFAULT_BOUNDS = (-130.0, -50.0, 140.0, 70.0)


def load_country_bounds(geojson_path: Path) -> Dict[str, Tuple[float, float, float, float]]:
    if not geojson_path.exists():
        return {}
    payload = json.loads(geojson_path.read_text())
    bounds: Dict[str, Tuple[float, float, float, float]] = {}
    for feature in payload.get("features", []):
        props = feature.get("properties", {})
        name = props.get("name") or props.get("ADMIN") or props.get("NAME")
        coords = feature.get("geometry", {}).get("coordinates")
        if not name or not coords:
            continue
        lats = []
        lons = []
        def _walk(c):
            if isinstance(c[0], (float, int)):
                lons.append(c[0])
                lats.append(c[1])
            else:
                for item in c:
                    _walk(item)
        _walk(coords)
        if not lats or not lons:
            continue
        bounds[name] = (min(lons), min(lats), max(lons), max(lats))
    return bounds


def _mask_from_bounds(shape: Tuple[int, int], bounds: Tuple[float, float, float, float], grid_bounds: Tuple[float, float, float, float]) -> np.ndarray:
    lon_min, lat_min, lon_max, lat_max = grid_bounds
    h, w = shape
    lats = np.linspace(lat_min, lat_max, h)
    lons = np.linspace(lon_min, lon_max, w)
    lat_mask = (lats >= bounds[1]) & (lats <= bounds[3])
    lon_mask = (lons >= bounds[0]) & (lons <= bounds[2])
    return np.outer(lat_mask, lon_mask)


def get_country_hazard_summary(
    country_name: str,
    hazard_index: np.ndarray,
    pollutants: Dict[str, np.ndarray],
    fire_points: List[Dict],
    country_bounds: Dict[str, Tuple[float, float, float, float]],
    grid_bounds: Tuple[float, float, float, float] = DEFAULT_BOUNDS,
) -> Dict:
    bounds = country_bounds.get(country_name)
    if not bounds:
        return {
            "country": country_name,
            "hazard_score": 0.0,
            "severity": "Safe",
            "wildfire_detections": 0,
            "dominant_pollutant": "Unknown",
        }
    mask = _mask_from_bounds(hazard_index.shape, bounds, grid_bounds)
    masked = np.where(mask, hazard_index, np.nan)
    avg = float(np.nanmean(masked)) if np.any(mask) else 0.0
    severity = classify_score(avg)

    dominant = "Unknown"
    max_val = -1.0
    for name, grid in pollutants.items():
        vals = np.where(mask, grid, np.nan)
        mean_val = float(np.nanmean(vals)) if np.any(mask) else 0.0
        if mean_val > max_val:
            max_val = mean_val
            dominant = name

    fire_count = 0
    for pt in fire_points:
        lat = pt.get("latitude")
        lon = pt.get("longitude")
        if lat is None or lon is None:
            continue
        if bounds[1] <= lat <= bounds[3] and bounds[0] <= lon <= bounds[2]:
            fire_count += 1

    return {
        "country": country_name,
        "hazard_score": round(avg, 2),
        "severity": severity,
        "wildfire_detections": fire_count,
        "dominant_pollutant": dominant,
    }


__all__ = ["load_country_bounds", "get_country_hazard_summary"]
