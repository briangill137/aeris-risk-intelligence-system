"""
Generate multi-horizon plume paths for map display.
"""
from __future__ import annotations

from typing import List, Dict

import numpy as np


def multi_horizon_paths(start_lat: float, start_lon: float, heading_deg: float, speed_kmh: float, horizons=(6, 12, 24, 48)) -> List[Dict]:
    paths = []
    for h in horizons:
        rad = np.radians(heading_deg)
        dlat = (speed_kmh * np.cos(rad) * h) / 111.0
        dlon = (speed_kmh * np.sin(rad) * h) / (111.0 * np.cos(np.radians(start_lat) + 1e-6))
        paths.append({"horizon": h, "lat": start_lat + dlat, "lon": start_lon + dlon})
    return paths


__all__ = ["multi_horizon_paths"]
