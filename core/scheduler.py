"""
Background scheduler for periodic data refresh.
"""
from __future__ import annotations

import logging
import threading
import time
from typing import Callable

logger = logging.getLogger(__name__)


def start_scheduler(task: Callable[[], None], interval_minutes: int = 30) -> threading.Thread:
    def _loop() -> None:
        while True:
            try:
                task()
            except Exception as exc:
                logger.warning("Scheduler task failed: %s", exc)
            time.sleep(interval_minutes * 60)

    thread = threading.Thread(target=_loop, daemon=True)
    thread.start()
    return thread


__all__ = ["start_scheduler"]
