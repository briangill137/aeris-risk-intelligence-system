"""
Wind field generator for global grid.
"""
from __future__ import annotations

import numpy as np
from typing import Tuple, Dict


def generate_wind_field(grid_size: Tuple[int, int], seed: int | None = None) -> Dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    h, w = grid_size
    direction = rng.uniform(0, 360, size=(h, w))
    speed = rng.uniform(5, 25, size=(h, w))  # km/h
    # components
    rad = np.radians(direction)
    wind_u = speed * np.sin(rad)
    wind_v = speed * np.cos(rad)
    return {"direction": direction, "speed": speed, "u": wind_u, "v": wind_v}


__all__ = ["generate_wind_field"]
