"""
Collect a single snapshot of public API data and optionally train models.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1]))

from core.global_training import global_training_task


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Collect public data and train global models.")
    parser.add_argument("--data-dir", type=Path, default=Path("data/demo"))
    parser.add_argument("--min-samples", type=int, default=500)
    parser.add_argument("--debug", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    result = global_training_task(args.data_dir, min_samples=args.min_samples, debug=args.debug)
    collect = result.get("collect", {})
    train = result.get("train", {})
    print("Collection:", collect.get("count", 0), "events")
    source_counts = collect.get("source_counts") or {}
    source_config = collect.get("source_configured") or {}
    if source_counts:
        print("Per-source counts:")
        for name, count in source_counts.items():
            status = "configured" if source_config.get(name) else "missing key"
            print(f"  - {name}: {count} ({status})")
    diagnostics = collect.get("diagnostics") or {}
    if diagnostics:
        print("Diagnostics:")
        for name, info in diagnostics.items():
            ok = info.get("ok")
            status = info.get("status_code")
            err = info.get("error")
            if ok:
                print(f"  - {name}: ok (status {status})")
            else:
                print(f"  - {name}: error {err} (status {status})")
    print("Training:", "trained" if train.get("trained") else "not trained", "samples", train.get("samples", 0))


if __name__ == "__main__":
    main()
