"""
Realtime training pipeline for City Intel model.
Collects live API-derived samples and retrains periodically.
"""
from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List

import pandas as pd

from core.city_intel import build_city_intel
from models.city_intel_model import FEATURES, TARGETS, train_model

DEFAULT_CITIES = [
    "Lahore",
    "Delhi",
    "Beijing",
    "Cairo",
    "Riyadh",
    "London",
    "New York",
    "Tokyo",
    "Sydney",
    "Sao Paulo",
    "Mexico City",
    "Jakarta",
]


def _now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _load_live_data(data_dir: Path) -> Dict:
    path = data_dir / "demo_result.json"
    if not path.exists():
        return {}
    try:
        return json.loads(path.read_text())
    except Exception:
        return {}


def _append_sample(row: Dict, csv_path: Path) -> None:
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame([row])
    if not csv_path.exists():
        df.to_csv(csv_path, index=False)
    else:
        df.to_csv(csv_path, mode="a", header=False, index=False)


def collect_training_batch(data_dir: Path, city_count: int = 3) -> int:
    live = _load_live_data(data_dir)
    if not live:
        return 0
    start = datetime.now(timezone.utc).minute % len(DEFAULT_CITIES)
    cities = [DEFAULT_CITIES[(start + i) % len(DEFAULT_CITIES)] for i in range(city_count)]
    csv_path = data_dir / "training" / "city_intel.csv"
    added = 0
    for city in cities:
        intel = build_city_intel(city, live, use_model=False)
        if intel.get("error"):
            continue
        forecast = intel.get("forecast") or {}
        air = intel.get("air") or {}
        air_vals = air.get("values") or {}
        weather = intel.get("weather") or {}
        row = {
            "city": intel.get("name"),
            "country": intel.get("country"),
            "timestamp": intel.get("timestamp"),
            "hazard_score": intel.get("hazard_score", 0.0),
            "no2": (intel.get("chemicals") or {}).get("no2", 0.0) or 0.0,
            "so2": (intel.get("chemicals") or {}).get("so2", 0.0) or 0.0,
            "o3": (intel.get("chemicals") or {}).get("o3", 0.0) or 0.0,
            "pm25": air_vals.get("pm25", 0.0) or 0.0,
            "pm10": air_vals.get("pm10", 0.0) or 0.0,
            "temperature": weather.get("temperature", 0.0) or 0.0,
            "wind_speed": weather.get("wind_speed", 0.0) or 0.0,
            "wind_direction": weather.get("wind_direction", 0.0) or 0.0,
            "rain_probability": weather.get("rain_probability_max", 0.0) or 0.0,
            "rain_mm": weather.get("rain_mm", 0.0) or 0.0,
            "risk_24h": forecast.get("risk_24h", 0.0) or 0.0,
            "risk_48h": forecast.get("risk_48h", 0.0) or 0.0,
            "risk_72h": forecast.get("risk_72h", 0.0) or 0.0,
            "washout_percent": forecast.get("washout_percent", 0.0) or 0.0,
        }
        _append_sample(row, csv_path)
        added += 1
    return added


def _count_samples(csv_path: Path) -> int:
    if not csv_path.exists():
        return 0
    try:
        with csv_path.open("r", encoding="utf-8") as handle:
            return max(sum(1 for _ in handle) - 1, 0)
    except Exception:
        return 0


def _status_path(data_dir: Path) -> Path:
    return data_dir / "training" / "city_intel_status.json"


def _load_status(path: Path) -> Dict:
    if not path.exists():
        return {}
    try:
        return json.loads(path.read_text())
    except Exception:
        return {}


def load_training_status(data_dir: Path) -> Dict:
    status_path = _status_path(data_dir)
    status = _load_status(status_path)
    csv_path = data_dir / "training" / "city_intel.csv"
    if "samples" not in status:
        status["samples"] = _count_samples(csv_path)
    if "last_train" not in status:
        status["last_train"] = "--"
    if "features" not in status:
        status["features"] = FEATURES
    if "targets" not in status:
        status["targets"] = TARGETS
    return status


def _save_status(path: Path, payload: Dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2))


def retrain_if_ready(
    data_dir: Path,
    min_samples: int = 200,
    retrain_interval_min: int = 360,
) -> bool:
    csv_path = data_dir / "training" / "city_intel.csv"
    sample_count = _count_samples(csv_path)
    if sample_count < min_samples:
        return False
    status_path = _status_path(data_dir)
    status = _load_status(status_path)
    last_train = status.get("last_train")
    if last_train:
        try:
            last_dt = datetime.fromisoformat(last_train.replace("Z", "+00:00"))
            if datetime.now(timezone.utc) - last_dt < pd.Timedelta(minutes=retrain_interval_min):
                return False
        except Exception:
            pass
    df = pd.read_csv(csv_path)
    model_path = Path("models/city_intel_model.joblib")
    checkpoint_dir = Path("models/checkpoints")
    train_model(df, model_path, checkpoint_dir)
    status.update(
        {
            "last_train": _now_iso(),
            "samples": sample_count,
            "features": FEATURES,
            "targets": TARGETS,
        }
    )
    _save_status(status_path, status)
    return True


def training_task(data_dir: Path) -> Dict:
    city_count = int(os.getenv("CITY_INTEL_TRAIN_CITY_COUNT", "3"))
    min_samples = int(os.getenv("CITY_INTEL_TRAIN_MIN_SAMPLES", "200"))
    retrain_interval = int(os.getenv("CITY_INTEL_TRAIN_INTERVAL_MIN", "360"))
    added = collect_training_batch(data_dir, city_count=city_count)
    trained = retrain_if_ready(data_dir, min_samples=min_samples, retrain_interval_min=retrain_interval)
    status_path = _status_path(data_dir)
    status = _load_status(status_path)
    if "samples" not in status:
        status["samples"] = _count_samples(data_dir / "training" / "city_intel.csv")
    if "last_train" not in status:
        status["last_train"] = "--"
    status["samples"] = _count_samples(data_dir / "training" / "city_intel.csv")
    status["features"] = FEATURES
    status["targets"] = TARGETS
    _save_status(status_path, status)
    return {"samples_added": added, "trained": trained}


__all__ = ["collect_training_batch", "retrain_if_ready", "training_task", "load_training_status"]
