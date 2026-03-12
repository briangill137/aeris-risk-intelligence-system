"""
Train and load a hazard event classifier from public data.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder

FEATURES: List[str] = [
    "lat",
    "lon",
    "intensity",
    "hour_utc",
]

SOURCE_COL = "source"
LABEL_COL = "hazard_type"


@dataclass
class HazardEventModel:
    model: Optional[RandomForestClassifier]
    label_encoder: Optional[LabelEncoder]
    feature_columns: List[str]

    def predict(self, frame: pd.DataFrame) -> Tuple[List[str], List[float]]:
        if self.model is None or self.label_encoder is None:
            return [], []
        x = frame[self.feature_columns].fillna(0.0).values
        probs = self.model.predict_proba(x)
        labels = self.label_encoder.inverse_transform(np.argmax(probs, axis=1))
        confidence = probs.max(axis=1)
        return labels.tolist(), confidence.tolist()


def _timestamp() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def _encode_sources(df: pd.DataFrame) -> pd.DataFrame:
    if SOURCE_COL not in df:
        return df
    return pd.get_dummies(df, columns=[SOURCE_COL], prefix="src")


def train_event_classifier(df: pd.DataFrame, out_path: Path, checkpoint_dir: Optional[Path] = None) -> Path:
    df = df.copy()
    for col in FEATURES + [SOURCE_COL, LABEL_COL]:
        if col not in df:
            df[col] = 0.0
    df = _encode_sources(df)
    feature_columns = FEATURES + [c for c in df.columns if c.startswith("src_")]
    x = df[feature_columns].fillna(0.0)
    label_encoder = LabelEncoder()
    y = label_encoder.fit_transform(df[LABEL_COL].astype(str))
    model = RandomForestClassifier(
        n_estimators=250,
        max_depth=14,
        random_state=42,
        n_jobs=-1,
    )
    model.fit(x, y)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "model": model,
        "label_encoder": label_encoder,
        "features": feature_columns,
        "trained_at": _timestamp(),
    }
    joblib.dump(payload, out_path)
    if checkpoint_dir:
        checkpoint_dir.mkdir(parents=True, exist_ok=True)
        checkpoint_path = checkpoint_dir / f"hazard_event_model_{_timestamp()}.joblib"
        joblib.dump(payload, checkpoint_path)
    return out_path


def load_event_model(path: Path) -> HazardEventModel:
    if not path.exists():
        return HazardEventModel(model=None, label_encoder=None, feature_columns=[])
    try:
        payload = joblib.load(path)
        return HazardEventModel(
            model=payload.get("model"),
            label_encoder=payload.get("label_encoder"),
            feature_columns=payload.get("features", []),
        )
    except Exception:
        return HazardEventModel(model=None, label_encoder=None, feature_columns=[])


__all__ = ["FEATURES", "HazardEventModel", "train_event_classifier", "load_event_model"]
