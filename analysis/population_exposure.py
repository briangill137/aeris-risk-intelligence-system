"""
Population exposure using WorldPop density if available.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict

import numpy as np
import rasterio


def load_population(path: Path) -> np.ndarray | None:
    if not path.exists():
        return None
    with rasterio.open(path) as src:
        arr = src.read(1)
    arr = np.nan_to_num(arr, nan=0.0)
    arr = arr / (arr.max() + 1e-6)
    return arr


def population_exposure(hazard: np.ndarray, pop: np.ndarray | None) -> Dict:
    if pop is None:
        h, w = hazard.shape
        lat = np.linspace(0.2, 1.0, h).reshape(-1, 1)
        lon = np.linspace(0.2, 1.0, w).reshape(1, -1)
        pop = lat * lon
    pop = pop / (pop.max() + 1e-6)
    exposure = hazard * pop
    return {
        "exposed_population": int(exposure.sum() * 1e6),
        "high_risk_population": int((exposure > 0.6).sum() * 5e4),
    }


__all__ = ["load_population", "population_exposure"]
