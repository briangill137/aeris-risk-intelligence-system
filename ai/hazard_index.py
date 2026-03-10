"""
Multi-gas hazard index computation and classification.
"""
from __future__ import annotations

import numpy as np
from pathlib import Path
from typing import Dict, Tuple


def _normalize(arr: np.ndarray) -> np.ndarray:
    arr = np.nan_to_num(arr, nan=0.0)
    mn, mx = arr.min(), arr.max()
    if mx - mn < 1e-6:
        return np.zeros_like(arr)
    return (arr - mn) / (mx - mn)


def compute_hazard_index(no2: np.ndarray, so2: np.ndarray, o3: np.ndarray) -> np.ndarray:
    h = 0.5 * _normalize(no2) + 0.3 * _normalize(so2) + 0.2 * _normalize(o3)
    return np.clip(h * 100, 0, 100)  # scale to 0-100


def classify(score: float) -> str:
    if score < 20:
        return "SAFE"
    if score < 40:
        return "MODERATE"
    if score < 60:
        return "HAZARDOUS"
    return "SEVERE"


def save_hazard_layer(layer: np.ndarray, out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(out_path, layer)


__all__ = ["compute_hazard_index", "classify", "save_hazard_layer"]
