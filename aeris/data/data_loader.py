"""
Real satellite data loader for NetCDF and GeoTIFF.
Returns numpy arrays normalized to 0-1.
"""
from __future__ import annotations

from pathlib import Path
from typing import Optional

import numpy as np
import xarray as xr
import rasterio


def _normalize(arr: np.ndarray) -> np.ndarray:
    arr = np.nan_to_num(arr, nan=0.0)
    mn, mx = arr.min(), arr.max()
    if mx - mn < 1e-6:
        return np.zeros_like(arr)
    return (arr - mn) / (mx - mn)


def load_netcdf_dataset(path: Path, var_name: Optional[str] = None) -> np.ndarray:
    ds = xr.open_dataset(path)
    if var_name is None:
        var_name = list(ds.data_vars)[0]
    arr = np.array(ds[var_name].values)
    arr = np.squeeze(arr)
    if arr.ndim == 3:
        arr = arr[0]
    return _normalize(arr)


def load_geotiff_dataset(path: Path) -> np.ndarray:
    with rasterio.open(path) as src:
        arr = src.read(1)
    return _normalize(arr)


__all__ = ["load_netcdf_dataset", "load_geotiff_dataset"]
