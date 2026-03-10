"""
Advection + diffusion of pollution field using wind vectors.
"""
from __future__ import annotations

import numpy as np
from scipy.ndimage import shift, gaussian_filter
from typing import Dict


def advect_pollution(field: np.ndarray, wind: Dict[str, np.ndarray], diffusion_sigma: float = 1.0, dt_hours: float = 1.0) -> np.ndarray:
    # wind u: east-west (lon), v: north-south (lat). Convert speed (km/h) to pixel shift assuming ~1 pixel per degree ~111 km.
    km_per_pixel = 111.0
    shift_x = (wind["u"] * dt_hours) / km_per_pixel
    shift_y = (wind["v"] * dt_hours) / km_per_pixel
    # average shifts over grid for simplicity
    dx = float(shift_x.mean())
    dy = float(shift_y.mean())
    advected = shift(field, shift=(dy, dx), mode="nearest", order=1)
    diffused = gaussian_filter(advected, sigma=diffusion_sigma)
    return diffused


__all__ = ["advect_pollution"]
