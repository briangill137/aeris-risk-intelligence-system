"""
Collect public API data for global model training.
"""
from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List

from data_sources import copernicus_api, nasa_firms, openaq, noaa_air_quality, sentinel5p


def _now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _append_jsonl(path: Path, items: List[Dict]) -> None:
    if not items:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        for item in items:
            handle.write(json.dumps(item) + "\n")


def collect_public_events(data_dir: Path, debug: bool = False) -> Dict:
    out_dir = data_dir / "training" / "raw"
    date_tag = datetime.now(timezone.utc).strftime("%Y%m%d")
    events: List[Dict] = []
    source_counts = {}
    source_config = {}
    firms_bbox = os.getenv("FIRMS_BBOX", "-180,-90,180,90")
    air_bbox = os.getenv("NOAA_AIR_QUALITY_BBOX", "")

    source_config["Sentinel-5P"] = sentinel5p.credentials_configured()
    if source_config["Sentinel-5P"]:
        cop_dir = data_dir / "copernicus"
        no2_events = sentinel5p.fetch_no2_events(cop_dir)
        so2_events = sentinel5p.fetch_so2_events(cop_dir)
        o3_events = sentinel5p.fetch_o3_events(cop_dir)
        events.extend(no2_events + so2_events + o3_events)
        source_counts["Sentinel-5P"] = len(no2_events) + len(so2_events) + len(o3_events)
    else:
        source_counts["Sentinel-5P"] = 0

    source_config["NASA FIRMS"] = nasa_firms.credentials_configured()
    if source_config["NASA FIRMS"]:
        fire_events = nasa_firms.fetch_fire_events(bbox=firms_bbox)
        events.extend(fire_events)
        source_counts["NASA FIRMS"] = len(fire_events)
    else:
        source_counts["NASA FIRMS"] = 0

    source_config["OpenAQ"] = openaq.credentials_configured()
    if source_config["OpenAQ"]:
        aq_events = openaq.fetch_measurements(parameters=["no2", "so2", "o3", "pm25", "pm10"])
        events.extend(aq_events)
        source_counts["OpenAQ"] = len(aq_events)
    else:
        source_counts["OpenAQ"] = 0

    source_config["NOAA Air Quality"] = noaa_air_quality.credentials_configured()
    if source_config["NOAA Air Quality"]:
        noaa_events = noaa_air_quality.fetch_air_quality(bbox=air_bbox)
        events.extend(noaa_events)
        source_counts["NOAA Air Quality"] = len(noaa_events)
    else:
        source_counts["NOAA Air Quality"] = 0

    stamped = []
    for event in events:
        event["ingested_at"] = _now_iso()
        stamped.append(event)

    _append_jsonl(out_dir / f"events_{date_tag}.jsonl", stamped)
    payload = {
        "count": len(stamped),
        "timestamp": _now_iso(),
        "source_counts": source_counts,
        "source_configured": source_config,
    }
    if debug:
        payload["diagnostics"] = {
            "Sentinel-5P": copernicus_api.debug_status(),
            "NASA FIRMS": nasa_firms.debug_status(),
            "OpenAQ": openaq.debug_status(),
            "NOAA Air Quality": noaa_air_quality.debug_status(),
        }
    return payload


__all__ = ["collect_public_events"]
