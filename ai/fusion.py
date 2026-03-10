"""
Multi-satellite data fusion for atmospheric layers.
Rescales and aligns diverse EO products to a common grid and returns a fused layer.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple

import numpy as np


def _resize_grid(arr: np.ndarray, target_shape: Tuple[int, int]) -> np.ndarray:
    """Simple 2D resize using separable 1D interpolation to avoid heavy deps."""
    h, w = arr.shape
    th, tw = target_shape
    x_old = np.linspace(0, w - 1, w)
    x_new = np.linspace(0, w - 1, tw)
    temp = np.zeros((h, tw))
    for i in range(h):
        temp[i] = np.interp(x_new, x_old, arr[i])
    y_old = np.linspace(0, h - 1, h)
    y_new = np.linspace(0, h - 1, th)
    out = np.zeros((th, tw))
    for j in range(tw):
        out[:, j] = np.interp(y_new, y_old, temp[:, j])
    return out


@dataclass
class FusionConfig:
    target_shape: Tuple[int, int] = (100, 140)
    weights: Dict[str, float] = None

    def __post_init__(self) -> None:
        if self.weights is None:
            self.weights = {"no2": 0.3, "so2": 0.2, "aerosol": 0.2, "smoke": 0.15, "dust": 0.15}


class FusionEngine:
    def __init__(self, config: FusionConfig) -> None:
        self.config = config

    def fuse(self, layers: Dict[str, np.ndarray]) -> np.ndarray:
        fused = np.zeros(self.config.target_shape, dtype=float)
        weight_sum = 0.0
        for key, weight in self.config.weights.items():
            if key not in layers:
                continue
            resized = _resize_grid(layers[key], self.config.target_shape)
            fused += weight * resized
            weight_sum += weight
        if weight_sum == 0:
            return fused
        fused /= weight_sum
        fused = np.clip(fused, 0.0, 1.0)
        return fused


__all__ = ["FusionEngine", "FusionConfig"]
