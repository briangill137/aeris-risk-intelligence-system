"""
Build datasets and train global hazard event models from public data.
"""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List

import pandas as pd

from core.public_data_collector import collect_public_events
from models.hazard_event_model import train_event_classifier


def _now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _raw_event_files(data_dir: Path) -> List[Path]:
    raw_dir = data_dir / "training" / "raw"
    if not raw_dir.exists():
        return []
    return sorted(raw_dir.glob("events_*.jsonl"))


def _load_events(data_dir: Path) -> List[Dict]:
    events: List[Dict] = []
    for path in _raw_event_files(data_dir):
        try:
            for line in path.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                events.append(json.loads(line))
        except Exception:
            continue
    return events


def build_event_dataset(data_dir: Path) -> pd.DataFrame:
    events = _load_events(data_dir)
    rows: List[Dict] = []
    for item in events:
        timestamp = item.get("timestamp") or item.get("datetime") or item.get("time") or _now_iso()
        try:
            hour = datetime.fromisoformat(str(timestamp).replace("Z", "+00:00")).hour
        except Exception:
            hour = 0
        rows.append(
            {
                "lat": item.get("lat") or item.get("latitude") or 0.0,
                "lon": item.get("lon") or item.get("longitude") or 0.0,
                "intensity": float(item.get("intensity", 0.0)),
                "hazard_type": str(item.get("hazard_type", "unknown")),
                "source": str(item.get("source", "unknown")),
                "hour_utc": hour,
            }
        )
    return pd.DataFrame(rows)


def _status_path(data_dir: Path) -> Path:
    return data_dir / "training" / "global_model_status.json"


def _save_status(data_dir: Path, payload: Dict) -> None:
    path = _status_path(data_dir)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2))


def train_global_models_if_ready(data_dir: Path, min_samples: int = 500) -> Dict:
    events_df = build_event_dataset(data_dir)
    if len(events_df) < min_samples:
        return {"trained": False, "samples": len(events_df)}
    model_path = Path("models/hazard_event_model.joblib")
    checkpoint_dir = Path("models/checkpoints")
    train_event_classifier(events_df, model_path, checkpoint_dir)
    status = {
        "last_train": _now_iso(),
        "samples": len(events_df),
        "model": str(model_path),
    }
    _save_status(data_dir, status)
    return {"trained": True, "samples": len(events_df)}


def global_training_task(data_dir: Path, min_samples: int = 500, debug: bool = False) -> Dict:
    collect = collect_public_events(data_dir, debug=debug)
    train = train_global_models_if_ready(data_dir, min_samples=min_samples)
    return {"collect": collect, "train": train}


__all__ = ["build_event_dataset", "train_global_models_if_ready", "global_training_task"]
