"""
Lightweight source classifier using heuristic linear scores.
"""
from __future__ import annotations

from typing import Tuple

import numpy as np

CLASSES = ["Wildfire", "Industrial emission", "Dust storm", "Chemical leak"]


def classify_source(no2: np.ndarray, so2: np.ndarray, smoke: np.ndarray, dust: np.ndarray) -> Tuple[str, float]:
    feats = {
        "Wildfire": 0.6 * smoke.mean() + 0.2 * so2.mean() + 0.2 * no2.mean(),
        "Industrial emission": 0.5 * no2.mean() + 0.3 * so2.mean() + 0.2 * smoke.mean(),
        "Dust storm": 0.7 * dust.mean() + 0.2 * o3_proxy(smoke) + 0.1 * no2.mean(),
        "Chemical leak": 0.6 * so2.mean() + 0.2 * no2.mean() + 0.2 * smoke.max(),
    }
    best = max(feats.items(), key=lambda kv: kv[1])
    conf = best[1] / (max(feats.values()) + 1e-6)
    return best[0], round(float(conf), 2)


def o3_proxy(smoke: np.ndarray) -> float:
    return float(np.clip(smoke.mean() * 0.4, 0, 1))


__all__ = ["classify_source", "CLASSES"]
