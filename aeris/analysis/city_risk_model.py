"""
City risk scoring based on nearest satellite grid values.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

CITIES = [
    ("Cairo", 30.0444, 31.2357),
    ("Los Angeles", 34.05, -118.25),
    ("Beijing", 39.9042, 116.4074),
    ("Delhi", 28.7041, 77.1025),
    ("Riyadh", 24.7136, 46.6753),
]


def nearest_cell(lat: float, lon: float, grid_shape: Tuple[int, int], bounds: Tuple[float, float, float, float]) -> Tuple[int, int]:
    lon_min, lat_min, lon_max, lat_max = bounds
    h, w = grid_shape
    i = int((lat - lat_min) / (lat_max - lat_min) * (h - 1))
    j = int((lon - lon_min) / (lon_max - lon_min) * (w - 1))
    return max(0, min(h - 1, i)), max(0, min(w - 1, j))


def compute_city_risk(gases: np.ndarray, dust: np.ndarray, smoke: np.ndarray, bounds: Tuple[float, float, float, float], out_path: Path) -> List[Dict]:
    results = []
    out_path.parent.mkdir(parents=True, exist_ok=True)
    for name, lat, lon in CITIES:
        i, j = nearest_cell(lat, lon, gases.shape, bounds)
        risk = 0.6 * gases[i, j] + 0.2 * dust[i, j] + 0.2 * smoke[i, j]
        results.append({"city": name, "lat": lat, "lon": lon, "risk": round(float(risk), 3)})
    out_path.write_text(json.dumps(results, indent=2))
    return results


__all__ = ["compute_city_risk", "CITIES"]
