"""
Simplified atmospheric digital twin for AERIS.
Maintains a grid state and simulates hazard spread with diffusion + advection.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import numpy as np


@dataclass
class TwinConfig:
    diffusion: float = 0.05
    advection: Tuple[int, int] = (-1, 1)  # (dy, dx) cell shifts per step
    decay: float = 0.98
    steps: int = 24  # ~24h horizon


class AtmosphereTwin:
    def __init__(self, base_state: np.ndarray, config: TwinConfig | None = None) -> None:
        self.state = base_state.copy()
        self.config = config or TwinConfig()

    def step(self) -> None:
        dy, dx = self.config.advection
        advected = np.roll(self.state, shift=dy, axis=0)
        advected = np.roll(advected, shift=dx, axis=1)
        # diffusion via neighbor averaging
        neighbors = (
            np.roll(self.state, 1, 0)
            + np.roll(self.state, -1, 0)
            + np.roll(self.state, 1, 1)
            + np.roll(self.state, -1, 1)
        ) / 4.0
        self.state = (
            self.config.decay * advected
            + self.config.diffusion * neighbors
            + (1 - self.config.decay - self.config.diffusion) * self.state
        )
        self.state = np.clip(self.state, 0.0, 1.0)

    def simulate(self, steps: int | None = None) -> np.ndarray:
        steps = steps or self.config.steps
        for _ in range(steps):
            self.step()
        return self.state.copy()


__all__ = ["AtmosphereTwin", "TwinConfig"]
