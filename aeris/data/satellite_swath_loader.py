"""
Satellite swath loader for Sentinel-5P gas products.
Converts swath lat/lon/value into gridded data for mapping.
"""
from __future__ import annotations

from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import xarray as xr
from scipy.interpolate import griddata


def load_swath(nc_path: Path, var_name: str) -> Dict[str, np.ndarray]:
    ds = xr.open_dataset(nc_path)
    # Sentinel-5P variable names can vary; use provided or first numeric var
    if var_name not in ds:
        var_name = list(ds.data_vars)[0]
    data = ds[var_name].values
    lat = ds["latitude"].values if "latitude" in ds else ds["lat"].values
    lon = ds["longitude"].values if "longitude" in ds else ds["lon"].values
    return {"lat": np.array(lat), "lon": np.array(lon), var_name: np.array(data)}


def swath_to_grid(swath: Dict[str, np.ndarray], target_shape: Tuple[int, int] = (180, 360), var_key: str | None = None) -> np.ndarray:
    var_key = var_key or [k for k in swath.keys() if k not in {"lat", "lon"}][0]
    lat = swath["lat"].ravel()
    lon = swath["lon"].ravel()
    values = swath[var_key].ravel()
    # remove invalids
    mask = ~np.isnan(values)
    lat, lon, values = lat[mask], lon[mask], values[mask]
    grid_lat = np.linspace(lat.min(), lat.max(), target_shape[0])
    grid_lon = np.linspace(lon.min(), lon.max(), target_shape[1])
    grid_lon_mesh, grid_lat_mesh = np.meshgrid(grid_lon, grid_lat)
    grid = griddata((lat, lon), values, (grid_lat_mesh, grid_lon_mesh), method="linear")
    grid = np.nan_to_num(grid, nan=0.0)
    return grid


__all__ = ["load_swath", "swath_to_grid"]
