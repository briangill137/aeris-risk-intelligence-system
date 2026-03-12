"""
Train the city intel risk model and save checkpoints.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from models.city_intel_model import generate_synthetic_data, train_model


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train the City Intel risk model.")
    parser.add_argument("--data", type=Path, default=Path("data/training/city_intel.csv"))
    parser.add_argument("--out", type=Path, default=Path("models/city_intel_model.joblib"))
    parser.add_argument("--checkpoint-dir", type=Path, default=Path("models/checkpoints"))
    parser.add_argument("--samples", type=int, default=2000)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.data.exists():
        df = pd.read_csv(args.data)
    else:
        df = generate_synthetic_data(args.samples)
    train_model(df, args.out, args.checkpoint_dir)
    print(f"Model saved: {args.out}")


if __name__ == "__main__":
    main()
