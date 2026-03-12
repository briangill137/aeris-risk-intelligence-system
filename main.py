"""
AERIS – Atmospheric Environmental Risk Intelligence System
Entry point for running demo simulation and launching the dashboard/API.
"""
from __future__ import annotations

import argparse
import asyncio
import os
from pathlib import Path

from ai.pipeline import DemoPipeline
from core.scheduler import start_scheduler
from core.city_intel_training import training_task
from core.global_training import global_training_task
from dashboard.app import run_dashboard


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="AERIS – Atmospheric Environmental Risk Intelligence System"
    )
    parser.add_argument(
        "--demo",
        action="store_true",
        help="Run the demo simulation pipeline and launch the dashboard.",
    )
    parser.add_argument(
        "--live-only",
        action="store_true",
        help="Require live satellite data. Fail if live data is unavailable.",
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path("data/demo"),
        help="Directory where demo data will be generated or read.",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=8050,
        help="Dashboard port (default: 8050).",
    )
    return parser.parse_args()


def run_demo(data_dir: Path, port: int, live_only: bool = False) -> None:
    data_dir.mkdir(parents=True, exist_ok=True)
    pipeline = DemoPipeline(data_dir=data_dir, live_only=live_only)
    results = pipeline.run()

    def refresh() -> None:
        pipeline.run()

    # Refresh live data every N minutes in the background.
    refresh_minutes = int(os.getenv("PIPELINE_REFRESH_MIN", "5"))
    start_scheduler(refresh, interval_minutes=refresh_minutes)

    # Train city intel model on live API data periodically.
    train_interval = int(os.getenv("CITY_INTEL_TRAIN_INTERVAL_MIN", "360"))

    def train_job() -> None:
        training_task(data_dir)

    start_scheduler(train_job, interval_minutes=train_interval)

    # Collect public data + retrain global hazard models.
    global_interval = int(os.getenv("GLOBAL_TRAIN_INTERVAL_MIN", "720"))

    def global_job() -> None:
        global_training_task(data_dir)

    start_scheduler(global_job, interval_minutes=global_interval)

    # Launch dashboard (Dash) using computed outputs
    run_dashboard(results, port=port)


def main() -> None:
    args = parse_args()
    if args.demo:
        run_demo(args.data_dir, args.port, live_only=args.live_only)
    else:
        print("Use --demo to run the simulation and launch the dashboard.")
        print("Example: python main.py --demo --port 8050")


if __name__ == "__main__":
    main()
