"""
Simple source attribution classifier for atmospheric anomalies.
Uses heuristic features (gas vs smoke vs dust) to assign probable source.
"""
from __future__ import annotations

from typing import Dict, Tuple

import numpy as np

CLASSES = [
    "Wildfire",
    "Industrial emissions",
    "Urban traffic pollution",
    "Dust storm desert origin",
    "Volcanic aerosol",
]


def attribute_source(no2: np.ndarray, so2: np.ndarray, o3: np.ndarray, smoke: np.ndarray, dust: np.ndarray) -> Tuple[str, float]:
    # crude heuristic scoring
    scores = {
        "Wildfire": float(smoke.mean() * 0.6 + o3.mean() * 0.2 + so2.mean() * 0.2),
        "Industrial emissions": float(no2.mean() * 0.5 + so2.mean() * 0.3 + o3.mean() * 0.2),
        "Urban traffic pollution": float(no2.mean() * 0.6 + o3.mean() * 0.2 + smoke.mean() * 0.2),
        "Dust storm desert origin": float(dust.mean() * 0.7 + o3.mean() * 0.1 + smoke.mean() * 0.2),
        "Volcanic aerosol": float(so2.mean() * 0.6 + dust.mean() * 0.2 + o3.mean() * 0.2),
    }
    best = max(scores.items(), key=lambda kv: kv[1])
    # normalize confidence
    conf = best[1] / (max(scores.values()) + 1e-6)
    return best[0], round(float(conf), 2)


__all__ = ["attribute_source"]
