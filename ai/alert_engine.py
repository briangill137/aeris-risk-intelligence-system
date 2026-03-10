"""
Global hazard alert engine combining anomaly detection and hazard index.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List

import numpy as np

from ai.hazard_index import classify


def build_alerts(anomaly_alerts: List[Dict], hazard_index: np.ndarray, gases: Dict[str, np.ndarray], out_path: Path) -> List[Dict]:
    alerts: List[Dict] = []
    # Top hazard cells
    flat = hazard_index.flatten()
    top_idx = np.argpartition(-flat, 20)[:20]
    h, w = hazard_index.shape
    for idx in top_idx:
        i, j = divmod(idx, w)
        score = float(hazard_index[i, j])
        if score < 40:
            continue
        alerts.append(
            {
                "location": f"{i},{j}",
                "hazard_level": classify(score),
                "gas": "MULTI",
                "confidence": round(min(score / 100, 0.95), 2),
                "description": "Elevated composite hazard index",
            }
        )
    # Merge anomaly alerts
    alerts.extend(
        {
            "location": a["region"],
            "hazard_level": "SEVERE" if a.get("z_score", 0) > 3 else "HAZARDOUS",
            "gas": a["gas"],
            "confidence": min(0.7 + 0.05 * a.get("z_score", 0), 0.98),
            "description": "Possible industrial emission spike",
        }
        for a in anomaly_alerts
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(alerts, indent=2))
    return alerts


__all__ = ["build_alerts"]
