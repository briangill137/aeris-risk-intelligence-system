"""
48-hour digital twin forecast using wind advection and diffusion.
"""
from __future__ import annotations

from typing import Dict

import numpy as np
from aeris.environment.wind_field import generate_wind_field
from aeris.simulation.plume_advection import advect_pollution


def forecast_digital_twin(current: np.ndarray) -> Dict[str, np.ndarray]:
    wind = generate_wind_field(current.shape, seed=11)
    horizons = {"6h": 0.25, "12h": 0.5, "24h": 1.0, "48h": 2.0}
    out = {}
    for label, mult in horizons.items():
        adj_wind = {"u": wind["u"] * mult, "v": wind["v"] * mult}
        out[label] = advect_pollution(current, adj_wind, diffusion_sigma=1.0 * mult, dt_hours=1.0)
    return out


__all__ = ["forecast_digital_twin"]
