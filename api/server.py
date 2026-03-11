"""
Minimal FastAPI server that can serve latest hazard outputs.
Not automatically launched in demo; run `uvicorn api.server:app --reload`.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict

import numpy as np

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware

from analysis.country_risk import load_country_bounds, get_country_hazard_summary

DATA_PATH = Path("data/demo/demo_result.json")
COUNTRY_GEOJSON = Path("data/geography/countries.geojson")

app = FastAPI(title="AERIS API", version="0.1.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


def _load_data() -> Dict[str, Any]:
    if not DATA_PATH.exists():
        raise HTTPException(status_code=404, detail="Demo data not found. Run main.py --demo first.")
    return json.loads(DATA_PATH.read_text())


@app.get("/health")
def health() -> Dict[str, str]:
    return {"status": "ok"}


@app.get("/risk/latest")
def latest_risk() -> Dict[str, Any]:
    return _load_data()


@app.get("/alerts")
def alerts() -> Dict[str, Any]:
    data = _load_data()
    return {"alerts": data.get("alerts", [])}


@app.get("/api/hazard/live")
def api_hazard_live() -> Dict[str, Any]:
    data = _load_data()
    return {
        "global_risk_index": data.get("global_risk_index"),
        "combined_hazard": data.get("combined_hazard"),
        "hazard_index_layer": data.get("hazard_index_layer"),
        "alerts": data.get("alerts", []),
        "timestamp": data.get("timeline", [{}])[0].get("timestamp", "T+0h") if data.get("timeline") else "T+0h",
    }


@app.get("/api/hazard/forecast")
def api_hazard_forecast() -> Dict[str, Any]:
    data = _load_data()
    return {
        "forecast": data.get("forecast", {}),
        "hazard_forecasts": data.get("hazard_forecasts", {}),
        "twin_future": data.get("twin_future", {}),
    }


@app.get("/api/hazard/events")
def api_hazard_events() -> Dict[str, Any]:
    data = _load_data()
    return {"events": data.get("hazard_events", [])}


@app.get("/api/city-risk")
def api_city_risk() -> Dict[str, Any]:
    data = _load_data()
    return {"cities": data.get("city_risks") or data.get("risk_table") or []}


@app.get("/api/plume-simulation")
def api_plume_simulation() -> Dict[str, Any]:
    data = _load_data()
    return {
        "plume": data.get("plume", {}),
        "plume_paths": data.get("plume_paths", []),
        "wind_field": data.get("wind_field", {}),
    }


@app.get("/api/pollution-trends")
def api_pollution_trends() -> Dict[str, Any]:
    data = _load_data()
    return {
        "risk_trend": data.get("risk_trend", []),
        "timeline": data.get("timeline", []),
        "gas_layers": {
            "no2": data.get("no2_layer"),
            "so2": data.get("so2_layer"),
            "o3": data.get("o3_layer"),
        },
    }


@app.get("/api/country-risk")
def api_country_risk(country: str) -> Dict[str, Any]:
    data = _load_data()
    bounds = load_country_bounds(COUNTRY_GEOJSON)
    hazard_index = np.array(data.get("hazard_index_layer", data.get("combined_hazard", [])))
    if hazard_index.ndim == 0:
        hazard_index = np.zeros((100, 140))
    pollutants = {
        "NO2": np.array(data.get("no2_layer", hazard_index)),
        "SO2": np.array(data.get("so2_layer", hazard_index)),
        "O3": np.array(data.get("o3_layer", hazard_index)),
        "Dust": np.array(data.get("dust_anomaly", hazard_index)),
        "Smoke": np.array(data.get("smoke_anomaly", hazard_index)),
    }
    fire_points = data.get("fire_points", [])
    return get_country_hazard_summary(country, hazard_index, pollutants, fire_points, bounds)


@app.get("/api/wildfire/live")
def api_wildfire_live() -> Dict[str, Any]:
    data = _load_data()
    return {"fires": data.get("fire_points", [])}


@app.get("/api/pollution/latest")
def api_pollution_latest() -> Dict[str, Any]:
    data = _load_data()
    return {
        "no2": data.get("no2_layer"),
        "so2": data.get("so2_layer"),
        "o3": data.get("o3_layer"),
        "timestamp": data.get("last_updated"),
    }


@app.get("/api/alerts/live")
def api_alerts_live() -> Dict[str, Any]:
    data = _load_data()
    return {"alerts": data.get("alerts", [])}


__all__ = ["app"]
