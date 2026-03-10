"""
Hybrid rule + simple ML-like weighting for source identification.
"""
from __future__ import annotations

from typing import Dict, Tuple
import numpy as np

CLASSES = ["Wildfire", "Industrial Emission", "Chemical Leak", "Dust Storm", "Volcanic Emission"]


def classify_source(no2: np.ndarray, so2: np.ndarray, aerosol: np.ndarray, dust: np.ndarray) -> Dict[str, float]:
    scores = {
        "Wildfire": 0.5 * aerosol.mean() + 0.3 * so2.mean() + 0.2 * no2.mean(),
        "Industrial Emission": 0.5 * no2.mean() + 0.3 * so2.mean() + 0.2 * aerosol.mean(),
        "Chemical Leak": 0.6 * so2.max() + 0.2 * no2.max() + 0.2 * aerosol.mean(),
        "Dust Storm": 0.7 * dust.mean() + 0.2 * aerosol.mean() + 0.1 * so2.mean(),
        "Volcanic Emission": 0.6 * so2.mean() + 0.2 * dust.mean() + 0.2 * aerosol.mean(),
    }
    best = max(scores.items(), key=lambda kv: kv[1])
    conf = best[1] / (max(scores.values()) + 1e-6)
    ranked = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)
    return {
        "source": best[0],
        "confidence": round(float(conf), 2),
        "ranked": [(k, round(float(v / (max(scores.values()) + 1e-6)), 2)) for k, v in ranked],
    }


__all__ = ["classify_source", "CLASSES"]
