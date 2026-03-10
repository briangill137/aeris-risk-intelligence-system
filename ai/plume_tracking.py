"""
Pollution plume tracking via simple segmentation + centroid shift estimation.
Uses consecutive fused layers to infer plume trajectory, direction, and speed.
"""
from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np

from ai.risk_index import WORLD_BOUNDS


def _centroid(mask: np.ndarray) -> Tuple[float, float]:
    ys, xs = np.nonzero(mask)
    if len(xs) == 0:
        return float(mask.shape[0] / 2), float(mask.shape[1] / 2)
    return float(ys.mean()), float(xs.mean())


def _advect_point(lat: float, lon: float, heading_deg: float, speed_kmh: float, hours: int = 1) -> Tuple[float, float]:
    # approximate: 1 deg lat ~=111 km; adjust lon by cos(lat)
    dist = speed_kmh * hours
    dlat = dist * np.cos(np.radians(heading_deg)) / 111.0
    dlon = dist * np.sin(np.radians(heading_deg)) / (111.0 * np.cos(np.radians(lat) + 1e-6))
    return lat + dlat, lon + dlon


def track_plume(sequence: List[np.ndarray], threshold: float = 0.6, wind_direction: float | None = None, wind_speed: float = 20.0) -> Dict:
    """
    sequence: list of 2D arrays ordered in time (oldest -> newest)
    """
    if len(sequence) < 2:
        raise ValueError("Need at least two frames to track a plume.")
    masks = [(arr > threshold) for arr in sequence]
    centroids = [_centroid(m) for m in masks]

    # convert pixel centroid to lat/lon using WORLD_BOUNDS
    h, w = sequence[0].shape
    lat_min, lat_max = WORLD_BOUNDS[1], WORLD_BOUNDS[3]
    lon_min, lon_max = WORLD_BOUNDS[0], WORLD_BOUNDS[2]
    lats = np.linspace(lat_min, lat_max, h)
    lons = np.linspace(lon_min, lon_max, w)

    traj_points = []
    for t, (cy, cx) in enumerate(centroids):
        lat = float(lats[int(np.clip(cy, 0, h - 1))])
        lon = float(lons[int(np.clip(cx, 0, w - 1))])
        traj_points.append({"t": t, "lat": lat, "lon": lon})

    # direction & speed estimate (deg per timestep -> simplistic)
    dy = centroids[-1][0] - centroids[0][0]
    dx = centroids[-1][1] - centroids[0][1]
    heading_rad = np.arctan2(dx, dy)  # swap for intuitive compass-ish
    heading_deg = (np.degrees(heading_rad) + 360) % 360
    pixel_speed = np.sqrt(dx ** 2 + dy ** 2) / max(1, len(sequence) - 1)

    heading_used = wind_direction if wind_direction is not None else heading_deg
    # predict next 24h path using wind heading/speed
    predicted_path = []
    if traj_points:
        start_lat, start_lon = traj_points[-1]["lat"], traj_points[-1]["lon"]
        for h_step in range(1, 25):
            plat, plon = _advect_point(start_lat, start_lon, heading_used, wind_speed, hours=h_step)
            predicted_path.append({"t": h_step, "lat": plat, "lon": plon})

    return {
        "trajectory": traj_points,
        "heading_deg": round(float(heading_used), 1),
        "speed_px_per_step": round(float(pixel_speed), 2),
        "predicted_path": predicted_path,
    }


__all__ = ["track_plume"]
