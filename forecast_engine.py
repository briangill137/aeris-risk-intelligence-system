"""
Simple atmospheric hazard forecast engine producing 6h/24h/72h projections.
"""
from __future__ import annotations

from typing import Dict

import numpy as np
from aeris.environment.wind_field import generate_wind_field
from aeris.simulation.plume_advection import advect_pollution


def forecast_horizons(current: np.ndarray) -> Dict[str, np.ndarray]:
    wind = generate_wind_field(current.shape, seed=7)
    forecasts = {}
    horizons = {"6h": 0.25, "24h": 1.0, "72h": 3.0}
    for label, multiplier in horizons.items():
        # stronger advection for longer horizons
        adj_wind = {"u": wind["u"] * multiplier, "v": wind["v"] * multiplier}
        forecasts[label] = advect_pollution(current, adj_wind, diffusion_sigma=1.2 * multiplier, dt_hours=1.0)
    return forecasts


__all__ = ["forecast_horizons"]
