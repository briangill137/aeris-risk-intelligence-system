"""
Gaussian spatial smoothing for raster layers.
"""
from __future__ import annotations

import numpy as np
from scipy.ndimage import gaussian_filter


def smooth(grid: np.ndarray, sigma: float = 2.0) -> np.ndarray:
    return gaussian_filter(grid, sigma=sigma, mode="nearest")


__all__ = ["smooth"]
