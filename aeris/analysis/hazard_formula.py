"""
Transparent hazard index formulation and classification.
"""
from __future__ import annotations

import numpy as np

FORMULA_TEXT = "Hazard = 0.35*NO2 + 0.25*SO2 + 0.15*Aerosol + 0.15*Dust + 0.10*Smoke (normalized)"


def normalize(arr: np.ndarray) -> np.ndarray:
    arr = np.nan_to_num(arr, nan=0.0)
    mn, mx = arr.min(), arr.max()
    if mx - mn < 1e-6:
        return np.zeros_like(arr)
    return (arr - mn) / (mx - mn)


def hazard_score(
    no2: np.ndarray,
    so2: np.ndarray,
    o3: np.ndarray | None = None,
    aerosol: np.ndarray | None = None,
    dust: np.ndarray | None = None,
    smoke: np.ndarray | None = None,
) -> np.ndarray:
    if aerosol is None and dust is None and smoke is None:
        base_o3 = np.zeros_like(no2) if o3 is None else o3
        return np.clip(0.5 * normalize(no2) + 0.3 * normalize(so2) + 0.2 * normalize(base_o3), 0, 1)
    aero = np.zeros_like(no2) if aerosol is None else aerosol
    dst = np.zeros_like(no2) if dust is None else dust
    smk = np.zeros_like(no2) if smoke is None else smoke
    return np.clip(
        0.35 * normalize(no2)
        + 0.25 * normalize(so2)
        + 0.15 * normalize(aero)
        + 0.15 * normalize(dst)
        + 0.10 * normalize(smk),
        0,
        1,
    )


def hazard_level(score: float) -> str:
    if score < 0.2:
        return "SAFE"
    if score < 0.4:
        return "MODERATE"
    if score < 0.6:
        return "HAZARDOUS"
    return "SEVERE"


__all__ = ["FORMULA_TEXT", "hazard_score", "hazard_level", "normalize"]
