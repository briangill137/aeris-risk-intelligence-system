"""
Automated hazard alerts and logging for AERIS.
"""
from __future__ import annotations

import datetime as dt
from pathlib import Path
from typing import Dict, List

import numpy as np


def generate_alerts(gas: np.ndarray, smoke: np.ndarray, dust: np.ndarray, aerosol: np.ndarray) -> List[Dict]:
    now = dt.datetime.utcnow().isoformat() + "Z"
    alerts = []
    rules = [
        ("NO2 spike detected", gas, 0.7),
        ("Wildfire smoke expansion", smoke, 0.65),
        ("Dust storm intensifying", dust, 0.6),
        ("Aerosol anomaly", aerosol, 0.6),
    ]
    for title, grid, th in rules:
        if float(grid.max()) >= th:
            alerts.append(
                {
                    "title": title,
                    "severity": round(float(grid.max()), 2),
                    "time": now,
                    "location": "auto-detected grid cell",
                }
            )
    return alerts


def log_alerts(alerts: List[Dict], log_path: Path) -> None:
    if not alerts:
        return
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("a", encoding="utf-8") as f:
        for alert in alerts:
            f.write(f"{alert['time']} | {alert['title']} | severity={alert['severity']} | {alert['location']}\n")


__all__ = ["generate_alerts", "log_alerts"]
