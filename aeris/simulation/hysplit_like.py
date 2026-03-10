"""
Simplified HYSPLIT-style forward trajectory using wind fields.
"""
from __future__ import annotations

import numpy as np
from typing import List, Dict


def forward_trajectory(start_lat: float, start_lon: float, wind_dir_deg: float, wind_speed_kmh: float, hours: int = 24, step_h: int = 1) -> List[Dict]:
    traj = []
    lat, lon = start_lat, start_lon
    for t in range(0, hours + 1, step_h):
        traj.append({"t": t, "lat": lat, "lon": lon})
        # move
        rad = np.radians(wind_dir_deg)
        dlat = (wind_speed_kmh * np.cos(rad) * step_h) / 111.0
        dlon = (wind_speed_kmh * np.sin(rad) * step_h) / (111.0 * np.cos(np.radians(lat) + 1e-6))
        lat += dlat
        lon += dlon
    return traj


__all__ = ["forward_trajectory"]
