"""
Lightweight neural modules and wrappers for AERIS hazard detection.
These are intentionally small to run on CPU while demonstrating structure.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, List, Tuple

import numpy as np
import torch
import torch.nn as nn


def build_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


class GasAnomalyDetector(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(1, 8, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(8, 16, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(16, 1, 1),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # x: [B,1,H,W]
        return self.net(x)


class AutoencoderAnomaly(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(1, 8, 3, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(8, 16, 3, stride=2, padding=1),
            nn.ReLU(),
        )
        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(16, 8, 4, stride=2, padding=1),
            nn.ReLU(),
            nn.ConvTranspose2d(8, 1, 4, stride=2, padding=1),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = self.encoder(x)
        return self.decoder(z)

    def reconstruction_error(self, arr: np.ndarray) -> np.ndarray:
        tensor = torch.tensor(arr[None, None, :, :], dtype=torch.float32)
        recon = self.forward(tensor).detach().numpy()[0, 0]
        return np.abs(recon - arr)


@dataclass
class TorchModelWrapper:
    model: nn.Module
    device: torch.device

    def __post_init__(self) -> None:
        self.model.to(self.device)
        self.model.eval()

    @torch.no_grad()
    def predict_probability_map(self, arr: np.ndarray) -> np.ndarray:
        tensor = (
            torch.tensor(arr[None, None, :, :], dtype=torch.float32).to(self.device)
        )
        out = self.model(tensor).cpu().numpy()[0, 0]
        # Normalize to 0-1 for risk
        out = (out - out.min()) / (out.max() - out.min() + 1e-6)
        return out

    @torch.no_grad()
    def reconstruction_error(self, arr: np.ndarray) -> np.ndarray:
        if not hasattr(self.model, "reconstruction_error"):
            raise AttributeError("Underlying model lacks reconstruction_error method.")
        tensor = torch.tensor(arr[None, None, :, :], dtype=torch.float32).to(self.device)
        recon = self.model(tensor).cpu().numpy()[0, 0]
        return np.abs(recon - arr)


class RiskPredictor:
    """
    Tiny MLP to estimate city-level risk given aggregate hazard stats.
    """

    def __init__(self) -> None:
        self.weights = np.array([0.5, 0.3, 0.2])
        self.bias = 0.05

    def predict(self, features: np.ndarray) -> float:
        score = float(features @ self.weights + self.bias)
        return max(0.0, min(1.0, score))

    def predict_cities(
        self, cities: Iterable[Tuple[str, float, float]], mean_hazard: float, dust: float
    ) -> List[dict]:
        results = []
        for name, lat, lon in cities:
            features = np.array([mean_hazard, dust, np.sin(np.deg2rad(lat))**2])
            score = self.predict(features)
            results.append(
                {
                    "city": name,
                    "lat": lat,
                    "lon": lon,
                    "toxic_gas_risk": round(score * 0.9, 2),
                    "dust_storm_risk": round((score + dust) / 2, 2),
                    "industrial_emission_risk": round(score * 0.8 + 0.1, 2),
                }
            )
        return results


__all__ = [
    "GasAnomalyDetector",
    "AutoencoderAnomaly",
    "TorchModelWrapper",
    "RiskPredictor",
    "build_device",
]
