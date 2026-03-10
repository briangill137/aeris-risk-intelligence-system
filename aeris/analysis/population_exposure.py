"""
Population exposure estimation using a simple population density proxy.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import rasterio


def load_population_density(path: Path) -> Optional[np.ndarray]:
    if not path.exists():
        return None
    with rasterio.open(path) as src:
        arr = src.read(1)
    arr = np.nan_to_num(arr, nan=0.0)
    arr = arr / (arr.max() + 1e-6)
    return arr


def estimate_exposure(hazard: np.ndarray, population_density: np.ndarray | None = None) -> Dict:
    if population_density is None:
        # synthetic density: more people near mid-latitudes and longitudes
        h, w = hazard.shape
        lat = np.linspace(0.2, 1.0, h).reshape(-1, 1)
        lon = np.linspace(0.2, 1.0, w).reshape(1, -1)
        population_density = lat * lon
    population_density = population_density / (population_density.max() + 1e-6)
    exposure = hazard * population_density
    total = float(exposure.sum()) * 1e6  # scale factor to represent people
    high = float((exposure > 0.5).sum()) * 5e4
    return {
        "estimated_population": int(total),
        "high_exposure_population": int(high),
        "exposure_grid": exposure,
    }


def save_city_exposure(cities: List[Dict], hazard: np.ndarray, out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(cities, indent=2))


__all__ = ["estimate_exposure", "save_city_exposure"]
