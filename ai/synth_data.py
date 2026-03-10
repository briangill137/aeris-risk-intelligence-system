"""
Synthetic data generator for demo mode.
Creates small 100x140 grids that mimic satellite rasters.
"""
from __future__ import annotations

from pathlib import Path
from typing import Dict

import numpy as np


def load_or_make_demo_grid(path: Path, seed: int = 42) -> np.ndarray:
    if path.exists():
        return np.load(path)
    rng = np.random.default_rng(seed)
    base = rng.normal(loc=0.4, scale=0.12, size=(100, 140))
    # embed hotspots
    for _ in range(6):
        r, c = rng.integers(10, 90), rng.integers(10, 130)
        base[r - 5 : r + 5, c - 5 : c + 5] += rng.uniform(0.3, 0.6)
    arr = np.clip(base, 0, 1)
    np.save(path, arr)
    return arr


def generate_demo_rasters(data_dir: Path) -> Dict:
    data_dir.mkdir(parents=True, exist_ok=True)
    gas = load_or_make_demo_grid(data_dir / "sentinel5p_gas.npy", seed=1)
    aerosol = load_or_make_demo_grid(data_dir / "sentinel3_aerosol.npy", seed=2)
    smoke = load_or_make_demo_grid(data_dir / "modis_smoke.npy", seed=3)
    dust = load_or_make_demo_grid(data_dir / "dust_model.npy", seed=4)
    return {
        "meta": {"width": gas.shape[1], "height": gas.shape[0], "crs": "EPSG:4326"},
        "gas": gas,
        "aerosol": aerosol,
        "smoke": smoke,
        "dust": dust,
    }


__all__ = ["generate_demo_rasters", "load_or_make_demo_grid"]
