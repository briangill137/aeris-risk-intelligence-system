"""
Gaussian plume dispersion model for point sources.
"""
from __future__ import annotations

import numpy as np
from typing import Tuple


def gaussian_plume(source_x: int, source_y: int, emission_rate: float, wind_speed: float, stack_height: float, grid_shape: Tuple[int, int], sigma_y: float = 5.0, sigma_z: float = 3.0) -> np.ndarray:
    h, w = grid_shape
    x = np.arange(w)
    y = np.arange(h)
    X, Y = np.meshgrid(x, y)
    # distance downwind assumed along +x; rotate could be added upstream
    dx = X - source_x
    dy = Y - source_y
    dx = np.clip(dx, 1e-3, None)  # avoid divide by zero
    Q = emission_rate
    u = max(wind_speed, 1e-3)
    term = (Q / (2 * np.pi * u * sigma_y * sigma_z)) * np.exp(-(dy ** 2) / (2 * sigma_y ** 2)) * np.exp(-(0 - stack_height) ** 2 / (2 * sigma_z ** 2))
    concentration = term * np.exp(-(dx ** 2) / (2 * sigma_y ** 2))
    return concentration.astype(float)


__all__ = ["gaussian_plume"]
