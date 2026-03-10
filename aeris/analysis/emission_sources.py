"""
Detect localized emission sources from concentration grid.
"""
from __future__ import annotations

import numpy as np
from typing import List, Dict
from scipy.ndimage import maximum_filter


def detect_sources(grid: np.ndarray, threshold: float = 0.75, size: int = 3) -> List[Dict]:
    peaks = maximum_filter(grid, size=size)
    mask = (grid == peaks) & (grid >= threshold)
    coords = np.argwhere(mask)
    sources = []
    for i, j in coords:
        sources.append({"row": int(i), "col": int(j), "strength": round(float(grid[i, j]), 3)})
    return sources


__all__ = ["detect_sources"]
