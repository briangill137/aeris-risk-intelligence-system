"""
IDW-like interpolation using scipy.griddata for scattered satellite points.
"""
from __future__ import annotations

from pathlib import Path
from typing import Tuple

import numpy as np
from scipy.interpolate import griddata


def interpolate(lat: np.ndarray, lon: np.ndarray, values: np.ndarray, target_shape: Tuple[int, int] = (180, 360)) -> np.ndarray:
    mask = ~np.isnan(values)
    lat, lon, values = lat[mask], lon[mask], values[mask]
    grid_lat = np.linspace(lat.min(), lat.max(), target_shape[0])
    grid_lon = np.linspace(lon.min(), lon.max(), target_shape[1])
    grid_lon_mesh, grid_lat_mesh = np.meshgrid(grid_lon, grid_lat)
    grid = griddata((lat, lon), values, (grid_lat_mesh, grid_lon_mesh), method="linear")
    return np.nan_to_num(grid, nan=0.0)


def save_interpolation(grid: np.ndarray, out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(out_path, grid)


__all__ = ["interpolate", "save_interpolation"]
