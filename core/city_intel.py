"""
City intelligence helpers: geocode, weather, air chemistry, and risk heuristics.
"""
from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import requests

from analysis.hazard_index import classify_score
from core.cache import get_or_set
from data_sources import openaq
from models.city_intel_model import FEATURES, load_model

GEOCODE_URL = "https://geocoding-api.open-meteo.com/v1/search"
FORECAST_URL = "https://api.open-meteo.com/v1/forecast"

DEFAULT_BOUNDS: Tuple[float, float, float, float] = (-130.0, -50.0, 140.0, 70.0)
GEOCODE_TTL = 24 * 3600
WEATHER_TTL = 10 * 60
AIR_TTL = 10 * 60
MODEL_PATH = Path("models/city_intel_model.joblib")
_MODEL = None


def _now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def geocode_city(query: str) -> Optional[Dict]:
    key = f"geocode:{query.strip().lower()}"

    def _load() -> Optional[Dict]:
        try:
            response = requests.get(
                GEOCODE_URL,
                params={"name": query, "count": 1, "language": "en", "format": "json"},
                timeout=20,
            )
            if response.status_code >= 400:
                return None
            payload = response.json()
            results = payload.get("results") or []
            if not results:
                return None
            rec = results[0]
            return {
                "name": rec.get("name") or query,
                "country": rec.get("country") or rec.get("country_code"),
                "lat": float(rec.get("latitude")),
                "lon": float(rec.get("longitude")),
                "admin": rec.get("admin1"),
            }
        except Exception:
            return None

    return get_or_set(key, GEOCODE_TTL, _load)


def fetch_weather(lat: float, lon: float) -> Dict:
    key = f"weather:{lat:.3f}:{lon:.3f}"

    def _load() -> Dict:
        try:
            params = {
                "latitude": lat,
                "longitude": lon,
                "current": "temperature_2m,wind_speed_10m,wind_direction_10m,precipitation",
                "hourly": "precipitation_probability,precipitation,temperature_2m,wind_speed_10m,wind_direction_10m",
                "forecast_days": 3,
                "timezone": "UTC",
            }
            response = requests.get(FORECAST_URL, params=params, timeout=20)
            if response.status_code >= 400:
                return {}
            payload = response.json()
            current = payload.get("current") or {}
            hourly = payload.get("hourly") or {}
            precip_prob = (hourly.get("precipitation_probability") or [])[:24]
            precip = (hourly.get("precipitation") or [])[:24]
            wind_speed = (hourly.get("wind_speed_10m") or [])[:24]
            rain_hours = sum(1 for p in precip if p and p > 0.1)
            max_prob = max(precip_prob) if precip_prob else None
            total_precip = round(float(np.sum(precip)), 2) if precip else 0.0
            avg_wind = round(float(np.mean(wind_speed)), 2) if wind_speed else None
            return {
                "temperature": current.get("temperature_2m"),
                "wind_speed": current.get("wind_speed_10m"),
                "wind_direction": current.get("wind_direction_10m"),
                "precip_now": current.get("precipitation"),
                "rain_probability_max": max_prob,
                "rain_hours": rain_hours,
                "rain_mm": total_precip,
                "avg_wind_24h": avg_wind,
            }
        except Exception:
            return {}

    return get_or_set(key, WEATHER_TTL, _load)


def fetch_air_quality(lat: float, lon: float, radius_deg: float = 1.0) -> Dict:
    key = f"air:{lat:.3f}:{lon:.3f}"

    def _load() -> Dict:
        lon_min = lon - radius_deg
        lon_max = lon + radius_deg
        lat_min = lat - radius_deg
        lat_max = lat + radius_deg
        bbox = f"{lon_min},{lat_min},{lon_max},{lat_max}"
        events = openaq.fetch_measurements(bbox=bbox, limit=200, parameters=["no2", "so2", "o3", "pm25", "pm10"])
        values: Dict[str, List[float]] = {}
        for item in events:
            meta = item.get("meta") or {}
            param = str(meta.get("parameter") or item.get("hazard_type") or "").lower()
            raw = meta.get("raw_value")
            if raw is None:
                continue
            values.setdefault(param, []).append(float(raw))
        summary = {}
        for param, items in values.items():
            summary[param] = round(float(np.mean(items)), 2)
        return {"values": summary, "source": "OpenAQ"}

    return get_or_set(key, AIR_TTL, _load)


def _grid_value(grid: np.ndarray, lat: float, lon: float) -> float:
    lon_min, lat_min, lon_max, lat_max = DEFAULT_BOUNDS
    h, w = grid.shape
    i = int((lat - lat_min) / max(lat_max - lat_min, 1e-6) * (h - 1))
    j = int((lon - lon_min) / max(lon_max - lon_min, 1e-6) * (w - 1))
    i = min(max(i, 0), h - 1)
    j = min(max(j, 0), w - 1)
    return float(grid[i, j])


def _risk_forecast(score: float, wind_speed: Optional[float], rain_prob: Optional[float], rain_mm: float) -> Dict:
    wind_factor = 1.0 + min(max((wind_speed or 0) / 60.0, 0.0), 0.35)
    rain_factor = 1.0 - min((rain_prob or 0) / 100.0 * 0.25 + rain_mm * 0.01, 0.35)
    base = max(min(score, 100.0), 0.0)
    risk_24 = max(min(base * wind_factor * rain_factor, 100.0), 0.0)
    risk_48 = max(min(risk_24 * 0.98, 100.0), 0.0)
    risk_72 = max(min(risk_24 * 0.95, 100.0), 0.0)
    washout = max(min((rain_prob or 0) * 0.3 + rain_mm * 3.0, 65.0), 0.0)
    return {
        "risk_24h": round(risk_24, 1),
        "risk_48h": round(risk_48, 1),
        "risk_72h": round(risk_72, 1),
        "washout_percent": round(washout, 1),
    }


def _health_guidance(level: str) -> Tuple[str, List[str]]:
    if level in {"Critical", "Extreme"}:
        return (
            "Potential respiratory irritation and sensitive-group impacts.",
            [
                "Limit outdoor exposure and strenuous activity.",
                "Use certified masks and indoor filtration.",
                "Follow local health advisories and air-quality alerts.",
            ],
        )
    if level == "Dangerous":
        return (
            "Elevated irritation risk for sensitive groups.",
            [
                "Reduce outdoor activity during peak hours.",
                "Keep windows closed during plume passage.",
                "Monitor local advisories for vulnerable groups.",
            ],
        )
    if level == "Elevated":
        return (
            "Mild irritation possible for sensitive individuals.",
            [
                "Monitor air-quality updates.",
                "Avoid prolonged outdoor exposure if symptoms appear.",
                "Use indoor ventilation filters when available.",
            ],
        )
    return (
        "Low risk under current conditions.",
        [
            "Maintain regular monitoring.",
            "Be alert to sudden changes in wind or smoke.",
            "Follow standard air-quality guidance.",
        ],
    )


def _health_impacts(level: str, chemicals: Dict[str, Optional[float]]) -> List[str]:
    impacts = []
    if level in {"Critical", "Extreme"}:
        impacts.append("Possible respiratory irritation, coughing, and eye discomfort.")
        impacts.append("Higher risk for asthma, COPD, and cardiovascular conditions.")
    elif level == "Dangerous":
        impacts.append("Short-term irritation possible; sensitive groups may feel symptoms.")
    elif level == "Elevated":
        impacts.append("Mild effects possible for sensitive individuals.")
    else:
        impacts.append("Minimal health impacts expected under current conditions.")
    no2 = chemicals.get("no2") or 0.0
    so2 = chemicals.get("so2") or 0.0
    if no2 > 0.6:
        impacts.append("NO2 elevation can aggravate airway inflammation.")
    if so2 > 0.6:
        impacts.append("SO2 elevation can cause throat irritation and bronchial constriction.")
    return impacts


def _health_groups(level: str, chemicals: Dict[str, Optional[float]]) -> List[str]:
    groups = [
        "Children and older adults",
        "People with asthma or chronic lung disease",
        "People with cardiovascular conditions",
        "Outdoor workers and athletes",
    ]
    if level in {"Safe", "Elevated"}:
        groups.append("Sensitive individuals during peak hours")
    if (chemicals.get("o3") or 0) > 0.6:
        groups.append("People sensitive to ozone and respiratory irritants")
    return groups


def _health_disclaimer() -> str:
    return "Informational only; not medical advice. Follow local health authority guidance."


def _wildfire_risk(weather: Dict) -> Dict:
    temp = float(weather.get("temperature") or 0.0)
    wind = float(weather.get("wind_speed") or 0.0)
    rain_prob = float(weather.get("rain_probability_max") or 0.0)
    rain_mm = float(weather.get("rain_mm") or 0.0)
    heat = min(max((temp - 20.0) / 20.0, 0.0), 1.0)
    wind_factor = min(max(wind / 30.0, 0.0), 1.0)
    dryness = 1.0 - min(max(rain_prob / 100.0 * 0.7 + rain_mm / 12.0 * 0.3, 0.0), 1.0)
    risk_score = 100.0 * (0.45 * heat + 0.35 * wind_factor + 0.20 * dryness)
    if risk_score < 20:
        level = "Low"
    elif risk_score < 40:
        level = "Guarded"
    elif risk_score < 60:
        level = "Elevated"
    elif risk_score < 80:
        level = "High"
    else:
        level = "Extreme"
    drivers = []
    if heat > 0.6:
        drivers.append("High temperature")
    if wind_factor > 0.5:
        drivers.append("Strong winds")
    if dryness > 0.6:
        drivers.append("Dry conditions / low rain")
    return {"risk_score": round(risk_score, 1), "risk_level": level, "drivers": drivers}


def _model_predict(features: Dict[str, float]) -> Optional[Dict]:
    global _MODEL
    if _MODEL is None:
        _MODEL = load_model(MODEL_PATH)
    if _MODEL and _MODEL.model is not None:
        return _MODEL.predict(features)
    return None


def _safe_slug(value: str) -> str:
    cleaned = "".join(ch for ch in value if ch.isalnum() or ch in ("-", "_")).strip()
    return cleaned.replace(" ", "_") or "city"


def save_city_report(intel: Dict, output_dir: Path) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    name = _safe_slug(intel.get("name") or intel.get("query") or "city")
    timestamp = intel.get("timestamp", _now_iso()).replace(":", "").replace("-", "")
    path = output_dir / f"intel_{name}_{timestamp}.md"
    weather = intel.get("weather") or {}
    forecast = intel.get("forecast") or {}
    air = intel.get("air") or {}
    chem = intel.get("chemicals") or {}
    impacts = intel.get("health_impacts") or []
    groups = intel.get("health_groups") or []
    controls = intel.get("controls") or []
    wildfire = intel.get("wildfire_risk") or {}
    lines = [
        f"# City Intel Report: {intel.get('name', intel.get('query', 'City'))}",
        f"- Timestamp: {intel.get('timestamp', '--')}",
        f"- Coordinates: {intel.get('lat', '--')}, {intel.get('lon', '--')}",
        f"- Hazard Score: {intel.get('hazard_score', '--')} ({intel.get('hazard_level', '--')})",
        "",
        "## Weather & Wind",
        f"- Temperature: {weather.get('temperature', '--')} C",
        f"- Wind Speed: {weather.get('wind_speed', '--')} km/h",
        f"- Wind Direction: {weather.get('wind_direction', '--')} deg",
        f"- Rain Chance (24h max): {weather.get('rain_probability_max', '--')}%",
        f"- Rain Hours (24h): {weather.get('rain_hours', '--')}",
        f"- Rain (24h): {weather.get('rain_mm', '--')} mm",
        "",
        "## Air Chemistry",
        f"- NO2: {chem.get('no2', '--')}",
        f"- SO2: {chem.get('so2', '--')}",
        f"- O3: {chem.get('o3', '--')}",
        f"- PM2.5: {air.get('values', {}).get('pm25', '--')}",
        f"- PM10: {air.get('values', {}).get('pm10', '--')}",
        "",
        "## Risk Forecast",
        f"- 24h: {forecast.get('risk_24h', '--')}",
        f"- 48h: {forecast.get('risk_48h', '--')}",
        f"- 72h: {forecast.get('risk_72h', '--')}",
        f"- Estimated Washout: {forecast.get('washout_percent', '--')}%",
        "",
        "## Wildfire Risk",
        f"- Risk: {wildfire.get('risk_score', '--')} ({wildfire.get('risk_level', '--')})",
        f"- Drivers: {', '.join(wildfire.get('drivers', [])) if wildfire.get('drivers') else '--'}",
        "",
        "## Health Impact",
        *[f"- {item}" for item in impacts],
        "## Sensitive Groups",
        *[f"- {item}" for item in groups],
        "",
        "## Control Guidance",
        *[f"- {item}" for item in controls],
        "",
        f"## Disclaimer\n- {intel.get('health_disclaimer', _health_disclaimer())}",
    ]
    path.write_text("\n".join(lines), encoding="utf-8")
    return path


def build_city_intel(query: str, live_data: Dict, use_model: bool = True) -> Dict:
    geo = geocode_city(query)
    if not geo:
        return {"error": "City not found. Try a different spelling."}
    lat = geo["lat"]
    lon = geo["lon"]
    weather = fetch_weather(lat, lon)
    air = fetch_air_quality(lat, lon)

    hazard_layer = np.array(live_data.get("hazard_index_layer") or live_data.get("hazard_score_grid") or [])
    no2 = np.array(live_data.get("no2_layer") or [])
    so2 = np.array(live_data.get("so2_layer") or [])
    o3 = np.array(live_data.get("o3_layer") or [])

    hazard_score = _grid_value(hazard_layer, lat, lon) if hazard_layer.size else 0.0
    hazard_level = classify_score(hazard_score)
    chemicals = {
        "no2": _grid_value(no2, lat, lon) if no2.size else None,
        "so2": _grid_value(so2, lat, lon) if so2.size else None,
        "o3": _grid_value(o3, lat, lon) if o3.size else None,
    }

    feature_values = {
        "hazard_score": hazard_score,
        "no2": chemicals.get("no2") or 0.0,
        "so2": chemicals.get("so2") or 0.0,
        "o3": chemicals.get("o3") or 0.0,
        "pm25": air.get("values", {}).get("pm25", 0.0) if air else 0.0,
        "pm10": air.get("values", {}).get("pm10", 0.0) if air else 0.0,
        "temperature": weather.get("temperature", 0.0) if weather else 0.0,
        "wind_speed": weather.get("wind_speed", 0.0) if weather else 0.0,
        "wind_direction": weather.get("wind_direction", 0.0) if weather else 0.0,
        "rain_probability": weather.get("rain_probability_max", 0.0) if weather else 0.0,
        "rain_mm": weather.get("rain_mm", 0.0) if weather else 0.0,
    }
    model_forecast = _model_predict({k: feature_values.get(k, 0.0) for k in FEATURES}) if use_model else None
    forecast = model_forecast or _risk_forecast(
        hazard_score,
        weather.get("wind_speed") if weather else None,
        weather.get("rain_probability_max") if weather else None,
        weather.get("rain_mm", 0.0) if weather else 0.0,
    )
    health_note, controls = _health_guidance(hazard_level)
    impacts = _health_impacts(hazard_level, chemicals)
    groups = _health_groups(hazard_level, chemicals)
    wildfire = _wildfire_risk(weather or {})

    return {
        "query": query,
        "name": geo.get("name"),
        "country": geo.get("country"),
        "admin": geo.get("admin"),
        "lat": lat,
        "lon": lon,
        "timestamp": _now_iso(),
        "weather": weather,
        "air": air,
        "chemicals": chemicals,
        "hazard_score": round(hazard_score, 2),
        "hazard_level": hazard_level,
        "forecast": forecast,
        "forecast_source": "ML" if model_forecast else "Heuristic",
        "health_note": health_note,
        "health_impacts": impacts,
        "health_groups": groups,
        "controls": controls,
        "wildfire_risk": wildfire,
        "health_disclaimer": _health_disclaimer(),
    }


__all__ = ["geocode_city", "build_city_intel", "save_city_report"]
