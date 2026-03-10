"""
Rank global pollution hotspots from a grid.
"""
from __future__ import annotations

from typing import List, Dict

import numpy as np


def top_hotspots(grid: np.ndarray, top_n: int = 5) -> List[Dict]:
    flat = grid.flatten()
    idx = np.argpartition(-flat, top_n)[:top_n]
    h, w = grid.shape
    lats = np.linspace(-50, 70, h)
    lons = np.linspace(-130, 140, w)
    regions = []
    for id_ in idx:
        i, j = divmod(id_, w)
        regions.append({"region": f"{lats[i]:.1f}°, {lons[j]:.1f}°", "risk": round(float(grid[i, j]), 2)})
    regions.sort(key=lambda r: r["risk"], reverse=True)
    return regions


__all__ = ["top_hotspots"]
