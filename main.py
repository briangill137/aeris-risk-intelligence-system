"""
AERIS – Atmospheric Environmental Risk Intelligence System
Entry point for running demo simulation and launching the dashboard/API.
"""
from __future__ import annotations

import argparse
import asyncio
from pathlib import Path

from ai.pipeline import DemoPipeline
from core.scheduler import start_scheduler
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

    # Refresh live data every 5 minutes in the background.
    start_scheduler(refresh, interval_minutes=5)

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
