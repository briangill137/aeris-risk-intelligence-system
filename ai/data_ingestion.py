"""
Data ingestion connectors for real-world satellite EO products.
Designed to load small sample files (or synthetic placeholders) into
numpy rasters ready for downstream AI models.

Supported datasets (demo-ready):
- Sentinel-5P (NO2 / SO2) via NetCDF
- Sentinel-3 Aerosol Optical Depth via NetCDF
- MODIS wildfire smoke (GeoTIFF/NetCDF)
- NOAA dust storm indicators (NetCDF)
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict

import numpy as np
import rasterio
import xarray as xr

from ai.synth_data import generate_demo_rasters
from aeris.data.data_loader import load_netcdf_dataset, load_geotiff_dataset

SAMPLE_META = {
    "crs": "EPSG:4326",
    "bounds": [-130, -50, 140, 70],  # lon min, lat min, lon max, lat max
}


@dataclass
class DataIngestionConfig:
    data_dir: Path
    cache_file: str = "ingested_layers.npz"


class DataIngestionPipeline:
    def __init__(self, config: DataIngestionConfig) -> None:
        self.config = config
        self.cache_path = self.config.data_dir / self.config.cache_file
        self.config.data_dir.mkdir(parents=True, exist_ok=True)

    def load(self) -> Dict[str, np.ndarray]:
        """
        Returns dict of layers: no2, so2, aerosol, smoke, dust
        """
        if self.cache_path.exists():
            data = np.load(self.cache_path)
            return {k: data[k] for k in data}

        # Try to read real files if present, otherwise synthetic demo rasters.
        layers = {}
        sources = {
            "no2": ["sentinel5p_no2.nc", "sentinel5p_no2.tif"],
            "so2": ["sentinel5p_so2.nc", "sentinel5p_so2.tif"],
            "o3": ["sentinel5p_o3.nc", "sentinel5p_o3.tif"],
            "aerosol": ["sentinel3_aod.nc", "sentinel3_aerosol.tif"],
            "smoke": ["modis_smoke.nc", "modis_smoke.tif"],
            "dust": ["noaa_dust.nc", "noaa_dust.tif"],
        }

        for key, candidates in sources.items():
            arr = None
            for fname in candidates:
                fpath = self.config.data_dir / fname
                if fpath.suffix.lower() == ".nc" and fpath.exists():
                    arr = load_netcdf_dataset(fpath)
                    break
                if fpath.suffix.lower() == ".tif" and fpath.exists():
                    arr = load_geotiff_dataset(fpath)
                    break
            if arr is None:
                # fall back to synthetic
                arr = generate_demo_rasters(self.config.data_dir).get(
                    self._map_synthetic_key(key), np.zeros((100, 140))
                )
            layers[key] = self._normalize(arr)

        np.savez_compressed(self.cache_path, **layers)
        return layers

    def _read_netcdf(self, path: Path) -> np.ndarray:
        ds = xr.open_dataset(path)
        # pick the first data variable
        var = list(ds.data_vars)[0]
        data = ds[var].values
        # squeeze to 2D if needed
        data = np.squeeze(data)
        if data.ndim == 3:
            data = data[0]
        return np.array(data)

    def _read_geotiff(self, path: Path) -> np.ndarray:
        with rasterio.open(path) as src:
            arr = src.read(1)
        return arr

    def _normalize(self, arr: np.ndarray) -> np.ndarray:
        arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
        arr = arr.astype(float)
        # scale to 0-1
        mn, mx = arr.min(), arr.max()
        if mx - mn < 1e-6:
            return np.zeros_like(arr)
        return (arr - mn) / (mx - mn)

    def _map_synthetic_key(self, key: str) -> str:
        if key in {"no2", "so2"}:
            return "gas"
        if key == "o3":
            return "gas"
        if key == "aerosol":
            return "aerosol"
        if key == "smoke":
            return "smoke"
        if key == "dust":
            return "dust"
        return "gas"

    def export_metadata(self) -> None:
        meta_path = self.config.data_dir / "ingestion_meta.json"
        meta_path.write_text(json.dumps(SAMPLE_META, indent=2))


__all__ = ["DataIngestionPipeline", "DataIngestionConfig", "SAMPLE_META"]
