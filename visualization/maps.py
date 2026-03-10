"""
Helpers to convert numpy grids into GeoJSON-like heatmaps for the dashboard map.
"""
from __future__ import annotations

import numpy as np


def grid_to_heatmap_features(grid: np.ndarray, lat0: float = -50, lat1: float = 70, lon0: float = -130, lon1: float = 140):
    """
    Convert 2D grid into point features spaced across world bounds.
    Intended for quick demo visual overlays in Dash Leaflet / Plotly.
    """
    h, w = grid.shape
    lats = np.linspace(lat0, lat1, h)
    lons = np.linspace(lon0, lon1, w)
    features = []
    for i, lat in enumerate(lats):
        for j, lon in enumerate(lons):
            val = float(grid[i, j])
            if val < 0.05:
                continue  # drop near-zero cells for performance
            features.append(
                {
                    "type": "Feature",
                    "geometry": {"type": "Point", "coordinates": [lon, lat]},
                    "properties": {"value": val},
                }
            )
    return {"type": "FeatureCollection", "features": features}


__all__ = ["grid_to_heatmap_features"]
