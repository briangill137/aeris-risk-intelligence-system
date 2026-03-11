"""
Hazard index computation and severity classification.
"""
from __future__ import annotations

from typing import Tuple

import numpy as np


def _normalize(arr: np.ndarray) -> np.ndarray:
    arr = np.nan_to_num(arr, nan=0.0)
    mn, mx = float(arr.min()), float(arr.max())
    if mx - mn < 1e-6:
        return np.zeros_like(arr)
    return (arr - mn) / (mx - mn)


def compute_hazard_index(no2: np.ndarray, so2: np.ndarray, aerosol: np.ndarray, dust: np.ndarray, smoke: np.ndarray) -> np.ndarray:
    return 100 * np.clip(
        0.35 * _normalize(no2)
        + 0.25 * _normalize(so2)
        + 0.15 * _normalize(aerosol)
        + 0.15 * _normalize(dust)
        + 0.10 * _normalize(smoke),
        0,
        1,
    )


def classify_score(score: float) -> str:
    if score < 20:
        return "Safe"
    if score < 40:
        return "Elevated"
    if score < 60:
        return "Dangerous"
    if score < 80:
        return "Critical"
    return "Extreme"


def summarize(grid: np.ndarray) -> Tuple[float, str]:
    avg = float(np.nan_to_num(grid, nan=0.0).mean())
    return avg, classify_score(avg)


__all__ = ["compute_hazard_index", "classify_score", "summarize"]
