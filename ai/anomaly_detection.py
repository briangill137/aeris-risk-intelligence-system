"""
Z-score based pollution anomaly detection for NO2, SO2, O3 layers.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List

import numpy as np


def detect_anomalies(layers: Dict[str, np.ndarray], out_path: Path) -> List[Dict]:
    alerts: List[Dict] = []
    out_path.parent.mkdir(parents=True, exist_ok=True)

    for gas_key in ["no2", "so2", "o3"]:
        if gas_key not in layers:
            continue
        grid = layers[gas_key]
        mean = float(grid.mean())
        std = float(grid.std() + 1e-6)
        z_scores = (grid - mean) / std
        mask = z_scores > 2.5
        indices = np.argwhere(mask)
        for (i, j) in indices:
            val = float(grid[i, j])
            increase = ((val - mean) / (mean + 1e-6)) * 100
            alerts.append(
                {
                    "region": f"{i},{j}",
                    "gas": gas_key.upper(),
                    "type": "ANOMALY",
                    "increase_percent": round(increase, 2),
                    "z_score": round(float(z_scores[i, j]), 2),
                }
            )

    out_path.write_text(json.dumps(alerts, indent=2))
    return alerts


__all__ = ["detect_anomalies"]
