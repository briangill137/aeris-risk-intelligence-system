"""
NOAA weather.gov integration for wind and weather conditions.
"""
from __future__ import annotations

from typing import Dict

import requests

DEFAULT_TIMEOUT = 20


def _fetch_json(url: str) -> Dict:
    response = requests.get(url, timeout=DEFAULT_TIMEOUT, headers={"User-Agent": "AERIS/1.0"})
    response.raise_for_status()
    return response.json()


def fetch_wind_data(lat: float = 0.0, lon: float = 0.0) -> Dict:
    try:
        point = _fetch_json(f"https://api.weather.gov/points/{lat},{lon}")
        grid_url = point.get("properties", {}).get("forecastGridData")
        if not grid_url:
            return {"wind_speed": 10.0, "wind_direction": 180.0}
        grid = _fetch_json(grid_url)
        speed = grid.get("properties", {}).get("windSpeed", {}).get("values", [{}])[0].get("value", 10.0)
        direction = grid.get("properties", {}).get("windDirection", {}).get("values", [{}])[0].get("value", 180.0)
        return {"wind_speed": float(speed or 10.0), "wind_direction": float(direction or 180.0)}
    except Exception:
        return {"wind_speed": 10.0, "wind_direction": 180.0}


def fetch_weather_conditions(lat: float = 0.0, lon: float = 0.0) -> Dict:
    try:
        point = _fetch_json(f"https://api.weather.gov/points/{lat},{lon}")
        forecast_url = point.get("properties", {}).get("forecast")
        if not forecast_url:
            return {"temperature": None, "pressure": None}
        forecast = _fetch_json(forecast_url)
        period = forecast.get("properties", {}).get("periods", [{}])[0]
        return {
            "temperature": period.get("temperature"),
            "pressure": None,
            "short_forecast": period.get("shortForecast"),
        }
    except Exception:
        return {"temperature": None, "pressure": None}


__all__ = ["fetch_wind_data", "fetch_weather_conditions"]
