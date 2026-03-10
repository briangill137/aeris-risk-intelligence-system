"""
Temporal change detection between consecutive hazard maps.
"""
from __future__ import annotations

import numpy as np
from typing import Dict


def detect_change(current_map: np.ndarray, previous_map: np.ndarray) -> Dict[str, float]:
    delta = float(current_map.mean() - previous_map.mean())
    growth_rate = float(delta / (previous_map.mean() + 1e-6))
    risk_escalation = float(np.clip(current_map.max() - previous_map.max(), 0, 1))
    return {
        "delta": round(delta, 4),
        "growth_rate": round(growth_rate, 4),
        "risk_escalation": round(risk_escalation, 4),
    }


__all__ = ["detect_change"]
