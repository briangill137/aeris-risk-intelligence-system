"""
Lightweight temporal forecasting for atmospheric hazard trends (24-72h).
Uses a small LSTM to extrapolate aggregated hazard indices.
"""
from __future__ import annotations

from typing import Dict, List

import numpy as np
import torch
import torch.nn as nn


class HazardLSTM(nn.Module):
    def __init__(self, hidden_size: int = 16) -> None:
        super().__init__()
        self.lstm = nn.LSTM(input_size=1, hidden_size=hidden_size, num_layers=1, batch_first=True)
        self.head = nn.Linear(hidden_size, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.lstm(x)
        out = self.head(out)
        return out


class ForecastEngine:
    def __init__(self, device: torch.device) -> None:
        self.device = device
        self.model = HazardLSTM().to(device)
        self.model.eval()

    @torch.no_grad()
    def forecast(self, series: List[float], horizon_steps: int = 36) -> Dict[str, List[float]]:
        """
        series: historical hazard index values
        horizon_steps: number of future timesteps (~hourly). 24-72h => 24-72 steps
        """
        if len(series) < 8:
            series = list(series) + [series[-1]] * (8 - len(series))
        hist = torch.tensor(series, dtype=torch.float32, device=self.device).view(1, -1, 1)
        preds = self.model(hist)
        # naive extrapolation: repeat last hidden output for horizon
        last_hidden = preds[:, -1:, :]
        repeated = last_hidden.repeat(1, horizon_steps, 1)
        forecast = repeated.squeeze(-1).cpu().numpy().flatten()
        # post-process: clamp 0-1 and add slight trend
        trend = np.linspace(0, 0.1, horizon_steps)
        forecast = np.clip(forecast + trend, 0, 1)
        return {
            "steps": list(range(1, horizon_steps + 1)),
            "forecast": forecast.tolist(),
        }


__all__ = ["ForecastEngine"]
