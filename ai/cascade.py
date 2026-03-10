"""
Hazard cascade detection linking related atmospheric events.
"""
from __future__ import annotations

from typing import List, Dict

import numpy as np


def detect_cascades(smoke: np.ndarray, gas: np.ndarray, aerosol: np.ndarray) -> List[Dict]:
    cascades = []
    smoke_peak = float(smoke.max())
    gas_peak = float(gas.max())
    aerosol_peak = float(aerosol.max())
    if smoke_peak > 0.6 and gas_peak > 0.6:
        cascades.append(
            {
                "chain": "Wildfire smoke → downwind gas spike",
                "likelihood": round((smoke_peak + gas_peak) / 2, 2),
                "note": "Likely smoke-driven secondary pollution.",
            }
        )
    if aerosol_peak > 0.65 and gas_peak > 0.55:
        cascades.append(
            {
                "chain": "Industrial plume → aerosol rise → toxicity",
                "likelihood": round((aerosol_peak + gas_peak) / 2, 2),
                "note": "Correlated aerosol/gas anomaly detected.",
            }
        )
    if not cascades:
        cascades.append(
            {"chain": "No cascade detected", "likelihood": 0.1, "note": "Conditions stable"}
        )
    return cascades


__all__ = ["detect_cascades"]
