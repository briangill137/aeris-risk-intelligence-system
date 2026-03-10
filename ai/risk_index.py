"""
Global Atmospheric Risk Index computation utilities.
Produces a 0-100 score and extracts top-N hazardous regions.
"""
from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np

WORLD_BOUNDS = (-130, -50, 140, 70)  # lon_min, lat_min, lon_max, lat_max


def global_risk_index(gas: np.ndarray, aerosol: np.ndarray, dust: np.ndarray, smoke: np.ndarray) -> float:
    # Weighted aggregation -> 0-100
    weights = np.array([0.35, 0.25, 0.2, 0.2])
    means = np.array([gas.mean(), aerosol.mean(), dust.mean(), smoke.mean()])
    score01 = float(np.clip(weights @ means, 0, 1))
    return round(score01 * 100, 1)


def top_hazard_regions(combined: np.ndarray, top_n: int = 10) -> List[Dict]:
    h, w = combined.shape
    lon_min, lat_min, lon_max, lat_max = WORLD_BOUNDS
    lats = np.linspace(lat_min, lat_max, h)
    lons = np.linspace(lon_min, lon_max, w)
    flat = combined.flatten()
    idx = np.argpartition(-flat, top_n)[:top_n]
    regions = []
    for id_ in idx:
        i = id_ // w
        j = id_ % w
        regions.append(
            {
                "lat": float(lats[i]),
                "lon": float(lons[j]),
                "risk": round(float(combined[i, j]), 2),
            }
        )
    # sort descending by risk
    regions.sort(key=lambda r: r["risk"], reverse=True)
    return regions


__all__ = ["global_risk_index", "top_hazard_regions", "WORLD_BOUNDS"]
