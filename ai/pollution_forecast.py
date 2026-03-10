"""
Linear regression-based NO2 pollution forecast (day4) from the previous three days.
"""
from __future__ import annotations

from pathlib import Path
from typing import List

import numpy as np
from sklearn.linear_model import LinearRegression


def predict_no2(day_series: List[np.ndarray], out_path: Path) -> np.ndarray:
    """
    day_series: list of three 2D NO2 grids [day1, day2, day3]
    """
    assert len(day_series) == 3, "Provide exactly three consecutive NO2 layers."
    h, w = day_series[0].shape
    X = np.array([[0], [1], [2]])  # time steps
    preds = np.zeros((h, w), dtype=float)
    model = LinearRegression()
    for i in range(h):
        for j in range(w):
            y = np.array([day_series[0][i, j], day_series[1][i, j], day_series[2][i, j]])
            model.fit(X, y)
            preds[i, j] = model.predict(np.array([[3]]))[0]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(out_path, preds)
    return preds


__all__ = ["predict_no2"]
