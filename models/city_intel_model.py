"""
City intelligence ML model: training and prediction helpers.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.multioutput import MultiOutputRegressor

FEATURES: List[str] = [
    "hazard_score",
    "no2",
    "so2",
    "o3",
    "pm25",
    "pm10",
    "temperature",
    "wind_speed",
    "wind_direction",
    "rain_probability",
    "rain_mm",
]

TARGETS: List[str] = [
    "risk_24h",
    "risk_48h",
    "risk_72h",
    "washout_percent",
]


@dataclass
class CityIntelModel:
    model: Optional[MultiOutputRegressor]

    def predict(self, features: Dict[str, float]) -> Dict[str, float]:
        if self.model is None:
            return {}
        vector = np.array([[float(features.get(name, 0.0)) for name in FEATURES]])
        pred = self.model.predict(vector)[0]
        return {target: float(pred[i]) for i, target in enumerate(TARGETS)}


def _timestamp() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def load_model(path: Path) -> CityIntelModel:
    if not path.exists():
        return CityIntelModel(model=None)
    try:
        payload = joblib.load(path)
        model = payload.get("model") if isinstance(payload, dict) else payload
        return CityIntelModel(model=model)
    except Exception:
        return CityIntelModel(model=None)


def train_model(df: pd.DataFrame, out_path: Path, checkpoint_dir: Optional[Path] = None) -> Path:
    df = df.copy()
    for col in FEATURES + TARGETS:
        if col not in df:
            df[col] = 0.0
    x = df[FEATURES].fillna(0.0).values
    y = df[TARGETS].fillna(0.0).values
    estimator = MultiOutputRegressor(
        RandomForestRegressor(
            n_estimators=200,
            max_depth=12,
            random_state=42,
            n_jobs=-1,
        )
    )
    estimator.fit(x, y)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {"model": estimator, "features": FEATURES, "targets": TARGETS, "trained_at": _timestamp()}
    joblib.dump(payload, out_path)
    if checkpoint_dir:
        checkpoint_dir.mkdir(parents=True, exist_ok=True)
        checkpoint_path = checkpoint_dir / f"city_intel_model_{_timestamp()}.joblib"
        joblib.dump(payload, checkpoint_path)
    return out_path


def generate_synthetic_data(samples: int = 2000) -> pd.DataFrame:
    rng = np.random.default_rng(42)
    hazard = rng.uniform(5, 95, size=samples)
    no2 = rng.uniform(0.0, 1.0, size=samples)
    so2 = rng.uniform(0.0, 1.0, size=samples)
    o3 = rng.uniform(0.0, 1.0, size=samples)
    pm25 = rng.uniform(5, 120, size=samples)
    pm10 = rng.uniform(10, 180, size=samples)
    temp = rng.uniform(-2, 45, size=samples)
    wind = rng.uniform(0, 35, size=samples)
    wind_dir = rng.uniform(0, 360, size=samples)
    rain_prob = rng.uniform(0, 100, size=samples)
    rain_mm = rng.gamma(1.6, 1.2, size=samples)

    wind_factor = 1.0 + np.minimum(wind / 60.0, 0.35)
    rain_factor = 1.0 - np.minimum(rain_prob / 100.0 * 0.25 + rain_mm * 0.01, 0.35)
    risk_24 = np.clip(hazard * wind_factor * rain_factor, 0, 100)
    risk_48 = np.clip(risk_24 * 0.98, 0, 100)
    risk_72 = np.clip(risk_24 * 0.95, 0, 100)
    washout = np.clip(rain_prob * 0.3 + rain_mm * 3.0, 0, 65)

    return pd.DataFrame(
        {
            "hazard_score": hazard,
            "no2": no2,
            "so2": so2,
            "o3": o3,
            "pm25": pm25,
            "pm10": pm10,
            "temperature": temp,
            "wind_speed": wind,
            "wind_direction": wind_dir,
            "rain_probability": rain_prob,
            "rain_mm": rain_mm,
            "risk_24h": risk_24,
            "risk_48h": risk_48,
            "risk_72h": risk_72,
            "washout_percent": washout,
        }
    )


__all__ = ["FEATURES", "TARGETS", "CityIntelModel", "load_model", "train_model", "generate_synthetic_data"]
