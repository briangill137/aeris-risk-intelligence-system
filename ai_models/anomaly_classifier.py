"""
Hybrid rule + ML-style anomaly classifier for atmospheric hazards.
"""
from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np

CLASSES = [
    "wildfire_smoke",
    "dust_storm",
    "industrial_pollution",
    "chemical_leak",
    "volcanic_plume",
]


def _softmax(scores: Dict[str, float]) -> Dict[str, float]:
    vals = np.array([scores[c] for c in CLASSES], dtype=float)
    vals = vals - vals.max()
    exp = np.exp(vals)
    probs = exp / (exp.sum() + 1e-9)
    return {c: float(p) for c, p in zip(CLASSES, probs)}


def classify(features: Dict[str, float]) -> Dict[str, object]:
    no2 = float(features.get("no2", 0.0))
    so2 = float(features.get("so2", 0.0))
    aerosol = float(features.get("aerosol", 0.0))
    wildfire = float(features.get("wildfire", 0.0))
    dust = float(features.get("dust", 0.0))
    wind_speed = float(features.get("wind_speed", 0.0))
    wind_dir = float(features.get("wind_direction", 0.0))

    scores = {
        "wildfire_smoke": 1.2 * wildfire + 0.5 * aerosol + 0.2 * wind_speed,
        "dust_storm": 1.1 * dust + 0.3 * wind_speed + 0.2 * aerosol,
        "industrial_pollution": 0.9 * no2 + 0.7 * so2 + 0.2 * aerosol,
        "chemical_leak": 0.6 * so2 + 0.5 * no2 + 0.2 * (wind_speed / 20.0),
        "volcanic_plume": 0.7 * so2 + 0.6 * aerosol + 0.1 * (abs(wind_dir - 180) / 180.0),
    }

    # Rule boosts
    if wildfire > 0.7:
        scores["wildfire_smoke"] += 0.6
    if dust > 0.7:
        scores["dust_storm"] += 0.5
    if no2 > 0.7 or so2 > 0.7:
        scores["industrial_pollution"] += 0.4
    if so2 > 0.8 and aerosol > 0.6:
        scores["volcanic_plume"] += 0.5

    probs = _softmax(scores)
    top = max(probs.items(), key=lambda x: x[1])
    ranked = sorted(probs.items(), key=lambda x: x[1], reverse=True)
    return {
        "classification": top[0],
        "confidence": round(top[1], 2),
        "ranked": ranked,
    }


def classify_from_event(event: Dict[str, object], wind: Dict[str, float] | None = None) -> Dict[str, object]:
    hazard_type = str(event.get("hazard_type", "")).lower()
    intensity = float(event.get("intensity", 0.0))
    features = {
        "no2": intensity if "no2" in hazard_type else 0.0,
        "so2": intensity if "so2" in hazard_type else 0.0,
        "aerosol": intensity if "aerosol" in hazard_type or "pm" in hazard_type else 0.0,
        "wildfire": intensity if "fire" in hazard_type or "wild" in hazard_type else 0.0,
        "dust": intensity if "dust" in hazard_type else 0.0,
        "wind_speed": float((wind or {}).get("wind_speed", 10.0)),
        "wind_direction": float((wind or {}).get("wind_direction", 180.0)),
    }
    return classify(features)


__all__ = ["classify", "classify_from_event", "CLASSES"]
