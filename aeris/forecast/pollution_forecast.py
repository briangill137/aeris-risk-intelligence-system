"""
Time-series regression forecast for NO2, SO2, O3 (day4 prediction).
"""
from __future__ import annotations

from pathlib import Path
from typing import Dict, List

import numpy as np
from sklearn.linear_model import LinearRegression


def forecast_next(days: List[np.ndarray]) -> np.ndarray:
    assert len(days) == 3, "Need three daily grids."
    h, w = days[0].shape
    X = np.array([[0], [1], [2]])
    preds = np.zeros((h, w), dtype=float)
    model = LinearRegression()
    for i in range(h):
        for j in range(w):
            y = np.array([days[0][i, j], days[1][i, j], days[2][i, j]])
            model.fit(X, y)
            preds[i, j] = model.predict(np.array([[3]]))[0]
    return preds


def forecast_all(series: Dict[str, List[np.ndarray]], out_dir: Path) -> Dict[str, np.ndarray]:
    out_dir.mkdir(parents=True, exist_ok=True)
    outputs = {}
    for gas, day_list in series.items():
        pred = forecast_next(day_list)
        np.save(out_dir / f"{gas}_forecast_day4.npy", pred)
        outputs[gas] = pred
    return outputs


__all__ = ["forecast_all"]
