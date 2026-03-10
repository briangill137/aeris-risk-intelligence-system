"""
Satellite loader for real EO datasets (Sentinel-5P, MODIS AOD, NOAA dust).
Falls back to zeros if file missing.
"""
from __future__ import annotations

from pathlib import Path
from typing import Optional

import numpy as np
import rasterio
import xarray as xr


def _normalize(arr: np.ndarray) -> np.ndarray:
    arr = np.nan_to_num(arr, nan=0.0)
    mn, mx = arr.min(), arr.max()
    if mx - mn < 1e-6:
        return np.zeros_like(arr)
    return (arr - mn) / (mx - mn)


def _load_nc(path: Path, var_hint: Optional[str] = None) -> np.ndarray:
    ds = xr.open_dataset(path)
    var = var_hint or list(ds.data_vars)[0]
    arr = np.squeeze(np.array(ds[var].values))
    if arr.ndim == 3:
        arr = arr[0]
    return _normalize(arr)


def _load_tif(path: Path) -> np.ndarray:
    with rasterio.open(path) as src:
        arr = src.read(1)
    return _normalize(arr)


def load_sentinel_gas(data_dir: Path, gas: str = "no2") -> np.ndarray:
    for ext in (".nc", ".tif"):
        f = data_dir / f"sentinel5p_{gas}{ext}"
        if f.exists():
            return _load_nc(f, None) if ext == ".nc" else _load_tif(f)
    return np.zeros((100, 140))


def load_modis_aerosol(data_dir: Path) -> np.ndarray:
    for ext in (".nc", ".tif"):
        f = data_dir / f"modis_aerosol{ext}"
        if f.exists():
            return _load_nc(f, None) if ext == ".nc" else _load_tif(f)
    return np.zeros((100, 140))


def load_noaa_dust(data_dir: Path) -> np.ndarray:
    for ext in (".nc", ".tif"):
        f = data_dir / f"noaa_dust{ext}"
        if f.exists():
            return _load_nc(f, None) if ext == ".nc" else _load_tif(f)
    return np.zeros((100, 140))


__all__ = ["load_sentinel_gas", "load_modis_aerosol", "load_noaa_dust"]
