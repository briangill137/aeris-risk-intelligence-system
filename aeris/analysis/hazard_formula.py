"""
Transparent hazard index formulation and classification.
"""
from __future__ import annotations

import numpy as np

FORMULA_TEXT = "Hazard = 0.5·NO2 + 0.3·SO2 + 0.2·O3 (normalized)"


def normalize(arr: np.ndarray) -> np.ndarray:
    arr = np.nan_to_num(arr, nan=0.0)
    mn, mx = arr.min(), arr.max()
    if mx - mn < 1e-6:
        return np.zeros_like(arr)
    return (arr - mn) / (mx - mn)


def hazard_score(no2: np.ndarray, so2: np.ndarray, o3: np.ndarray) -> np.ndarray:
    return np.clip(0.5 * normalize(no2) + 0.3 * normalize(so2) + 0.2 * normalize(o3), 0, 1)


def hazard_level(score: float) -> str:
    if score < 0.2:
        return "SAFE"
    if score < 0.4:
        return "MODERATE"
    if score < 0.6:
        return "HAZARDOUS"
    return "SEVERE"


__all__ = ["FORMULA_TEXT", "hazard_score", "hazard_level", "normalize"]
