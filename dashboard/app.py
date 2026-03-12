"""
Dash dashboard for AERIS - Atmospheric Environmental Risk Intelligence System.
Glassmorphism UI with satellite layers, hazard analytics, and forecast panels.
"""
from __future__ import annotations

from datetime import datetime, timezone
import os
from pathlib import Path
from typing import Dict, List, Tuple
import json

import dash
from dash import Dash, dcc, html
from dash.dependencies import Input, Output, State, ALL
import dash_leaflet as dl
import numpy as np

from visualization.plots import (
    heatmap,
    trend_lines,
    forecast_plot,
    timeline_plot,
    plume_trajectory_plot,
)
from analysis.country_risk import load_country_bounds, get_country_hazard_summary
from core.city_intel import build_city_intel, geocode_city, save_city_report
from core.city_intel_training import load_training_status

DEFAULT_BOUNDS: Tuple[float, float, float, float] = (-130.0, -50.0, 140.0, 70.0)
COUNTRY_GEOJSON = Path("data/geography/countries.geojson")
MAX_LAYER_POINTS = 240
MAX_TIME_POINTS = 220
MAX_CLUSTER_POINTS = 120
MAX_SWATH_POINTS = 420
MAX_WIND_VECTORS = 140
CITY_LOOKUP = {
    "New York": (40.7128, -74.0060),
    "Los Angeles": (34.0522, -118.2437),
    "London": (51.5074, -0.1278),
    "Paris": (48.8566, 2.3522),
    "Tokyo": (35.6895, 139.6917),
    "Delhi": (28.7041, 77.1025),
    "Beijing": (39.9042, 116.4074),
    "Cairo": (30.0444, 31.2357),
    "Riyadh": (24.7136, 46.6753),
    "Sydney": (-33.8688, 151.2093),
    "Sao Paulo": (-23.5505, -46.6333),
    "Lagos": (6.5244, 3.3792),
    "Mexico City": (19.4326, -99.1332),
    "Jakarta": (-6.2088, 106.8456),
}


def _grid_to_heatmap_points(
    grid: np.ndarray,
    lat0: float = DEFAULT_BOUNDS[1],
    lat1: float = DEFAULT_BOUNDS[3],
    lon0: float = DEFAULT_BOUNDS[0],
    lon1: float = DEFAULT_BOUNDS[2],
    threshold: float = 0.02,
    max_points: int = MAX_LAYER_POINTS,
) -> List[List[float]]:
    h, w = grid.shape
    flat = grid.ravel()
    if threshold > 0:
        idx = np.where(flat >= threshold)[0]
    else:
        idx = np.arange(flat.size)
    if idx.size == 0:
        return []
    if idx.size > max_points:
        top_idx = idx[np.argpartition(flat[idx], -max_points)[-max_points:]]
    else:
        top_idx = idx
    rows, cols = np.divmod(top_idx, w)
    lats = np.linspace(lat0, lat1, h)
    lons = np.linspace(lon0, lon1, w)
    points = [
        [float(lats[r]), float(lons[c]), float(flat[k])]
        for r, c, k in zip(rows, cols, top_idx)
    ]
    return sorted(points, key=lambda p: p[2], reverse=True)


def _points_to_markers(points: List[List[float]], color: str) -> List[dl.CircleMarker]:
    return [
        dl.CircleMarker(
            center=[lat, lon],
            radius=3 + 6 * val,
            color=color,
            fill=True,
            fillColor=color,
            fillOpacity=0.15 + 0.6 * val,
            weight=1,
        )
        for lat, lon, val in points
    ]


def _hazard_color(intensity: float) -> str:
    if intensity >= 0.8:
        return "#ef4444"
    if intensity >= 0.6:
        return "#f59e0b"
    if intensity >= 0.4:
        return "#f5d547"
    return "#21d07a"


def _country_centroid(bounds: Tuple[float, float, float, float]) -> Tuple[float, float]:
    lon_min, lat_min, lon_max, lat_max = bounds
    return (lat_min + lat_max) / 2, (lon_min + lon_max) / 2


def _build_country_markers(country_rows: List[Dict], max_points: int = 80) -> List[dl.CircleMarker]:
    markers: List[dl.CircleMarker] = []
    for row in country_rows[:max_points]:
        bounds = row.get("bounds")
        if not bounds:
            continue
        lat, lon = _country_centroid(bounds)
        score = float(row.get("hazard_score", 0.0))
        color = _hazard_color(score / 100.0)
        markers.append(
            dl.CircleMarker(
                center=[lat, lon],
                radius=6,
                color=color,
                fill=True,
                fillColor=color,
                fillOpacity=0.7,
                children=dl.Popup(
                    html.Div(
                        [
                            html.Div(f"Country: {row.get('country')}", className="source-item"),
                            html.Div(f"Hazard: {score:.1f}", className="source-meta"),
                            html.Div(f"Severity: {row.get('severity', '--')}", className="source-meta"),
                            html.Div(f"Dominant: {row.get('dominant_pollutant', '--')}", className="source-meta"),
                            html.Div(f"Wildfires: {row.get('wildfire_detections', 0)}", className="source-meta"),
                        ],
                        className="analysis-meta",
                    )
                ),
            )
        )
    return markers


def _build_hazard_event_layer(events: List[Dict], layer_id: str = "hazard-events") -> dl.LayerGroup:
    markers: List[dl.CircleMarker] = []
    for event in events[:400]:
        lat = event.get("lat")
        lon = event.get("lon")
        if lat is None or lon is None:
            continue
        intensity = float(event.get("intensity", 0.0))
        color = _hazard_color(intensity)
        markers.append(
            dl.CircleMarker(
                center=[lat, lon],
                radius=6,
                color=color,
                fill=True,
                fillColor=color,
                fillOpacity=0.75,
                children=dl.Popup(
                    html.Div(
                        [
                            html.Div(f"Hazard: {event.get('hazard_type', '--')}", className="source-item"),
                            html.Div(f"Intensity: {intensity:.2f}", className="source-meta"),
                            html.Div(f"Classification: {event.get('classification', '--')}", className="source-meta"),
                            html.Div(f"Timestamp: {event.get('timestamp', '--')}", className="source-meta"),
                            html.Div(f"Source: {event.get('source', '--')}", className="source-meta"),
                        ],
                        className="analysis-meta",
                    )
                ),
            )
        )
    return dl.LayerGroup(id=layer_id, children=markers)


def _parse_latlon(value: str | None) -> Tuple[float, float] | None:
    if not value:
        return None
    parts = [p.strip() for p in value.split(",")]
    if len(parts) != 2:
        return None
    try:
        lat = float(parts[0])
        lon = float(parts[1])
    except ValueError:
        return None
    if not (-90 <= lat <= 90 and -180 <= lon <= 180):
        return None
    return lat, lon


def _haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    r = 6371.0
    phi1 = np.radians(lat1)
    phi2 = np.radians(lat2)
    dphi = np.radians(lat2 - lat1)
    dlambda = np.radians(lon2 - lon1)
    a = np.sin(dphi / 2) ** 2 + np.cos(phi1) * np.cos(phi2) * np.sin(dlambda / 2) ** 2
    return 2 * r * np.arctan2(np.sqrt(a), np.sqrt(1 - a))


def _filter_events_by_radius(events: List[Dict], center: Tuple[float, float], radius_km: float) -> List[Dict]:
    lat0, lon0 = center
    filtered = []
    for event in events:
        lat = event.get("lat")
        lon = event.get("lon")
        if lat is None or lon is None:
            continue
        if _haversine_km(lat0, lon0, float(lat), float(lon)) <= radius_km:
            filtered.append(event)
    return filtered


def _alert_items(alerts: List[Dict]) -> List[html.Div] | html.Div:
    if not alerts:
        return html.Div("No active alerts", className="alert empty")
    severity_rank = {"CRITICAL": 0, "HIGH": 1, "MODERATE": 2, "LOW": 3}
    def _sort_key(alert: Dict) -> Tuple[int, float]:
        sev = str(alert.get("severity") or alert.get("hazard_level") or "").upper()
        rank = severity_rank.get(sev, 4)
        numeric = alert.get("severity")
        try:
            numeric_val = float(numeric)
        except (TypeError, ValueError):
            numeric_val = 0.0
        return (rank, -numeric_val)

    ordered = sorted(alerts, key=_sort_key)
    return [
        html.Div(
            [
                html.Div(alert.get("title") or alert.get("type", "Alert"), className="alert-title"),
                html.Div(f"Severity: {alert.get('severity', alert.get('hazard_level', '--'))}", className="alert-severity"),
                html.Div(alert.get("summary") or alert.get("description") or alert.get("time", ""), className="alert-summary"),
                html.Div(f"Population: {alert.get('affected_population', '--')}", className="alert-summary"),
            ],
            className="alert",
        )
        for alert in ordered
    ]


def _build_satellite_grid() -> dl.LayerGroup:
    grid_lines = []
    for lat in range(-60, 81, 20):
        grid_lines.append(
            dl.Polyline(
                positions=[[lat, -180], [lat, 180]],
                color="#2d3a52",
                weight=1,
                opacity=0.4,
                dashArray="2 6",
            )
        )
    for lon in range(-180, 181, 30):
        grid_lines.append(
            dl.Polyline(
                positions=[[-70, lon], [80, lon]],
                color="#2d3a52",
                weight=1,
                opacity=0.4,
                dashArray="2 6",
            )
        )
    return dl.LayerGroup(grid_lines)


def _section_style(active: str, name: str) -> Dict[str, str]:
    return {"display": "block"} if active == name else {"display": "none"}


def _nearest_cell(lat: float, lon: float, grid_shape: Tuple[int, int]) -> Tuple[int, int]:
    lon_min, lat_min, lon_max, lat_max = DEFAULT_BOUNDS
    h, w = grid_shape
    i = int((lat - lat_min) / max(lat_max - lat_min, 1e-6) * (h - 1))
    j = int((lon - lon_min) / max(lon_max - lon_min, 1e-6) * (w - 1))
    return max(0, min(h - 1, i)), max(0, min(w - 1, j))


def _merge_city_entries(base: List[Dict], extra: List[Dict]) -> List[Dict]:
    merged: List[Dict] = []
    seen = set()
    for item in base + extra:
        name = item.get("city") or item.get("name")
        if not name:
            continue
        key = name.strip().lower()
        if key in seen:
            continue
        seen.add(key)
        merged.append(
            {
                "city": name,
                "lat": item.get("lat"),
                "lon": item.get("lon"),
            }
        )
    return merged


def _build_city_rows(
    city_entries: List[Dict],
    hazard_index: np.ndarray,
    gas: np.ndarray,
    so2: np.ndarray,
    o3: np.ndarray,
    dust: np.ndarray,
    smoke: np.ndarray,
) -> List[html.Div]:
    rows: List[html.Div] = []
    for city in city_entries:
        lat = city.get("lat")
        lon = city.get("lon")
        if lat is None or lon is None:
            continue
        i, j = _nearest_cell(lat, lon, gas.shape)
        vals = {
            "NO2": float(gas[i, j]),
            "SO2": float(so2[i, j]),
            "O3": float(o3[i, j]),
            "Dust": float(dust[i, j]),
            "Smoke": float(smoke[i, j]),
        }
        dominant = max(vals.items(), key=lambda x: x[1])[0]
        composite = float(hazard_index[i, j]) if hazard_index.size else float(np.mean(list(vals.values())))
        rows.append(
            html.Div(
                [
                    html.Div(city.get("city", "City"), className="city-name"),
                    html.Div(f"Risk {composite:.2f}", className="city-metric"),
                    html.Div(f"NO2 {vals['NO2']:.2f}", className="city-metric"),
                    html.Div(f"SO2 {vals['SO2']:.2f}", className="city-metric"),
                    html.Div(f"O3 {vals['O3']:.2f}", className="city-metric"),
                    html.Div(f"Dust {vals['Dust']:.2f}", className="city-metric"),
                    html.Div(f"Smoke {vals['Smoke']:.2f}", className="city-metric"),
                    html.Div(f"Dominant {dominant}", className="city-metric"),
                ],
                className="city-row city-wide",
            )
        )
    return rows


def _filter_points_by_bounds(points: List[List[float]], bounds: Tuple[float, float, float, float]) -> List[List[float]]:
    if not bounds:
        return points
    lon_min, lat_min, lon_max, lat_max = bounds
    return [p for p in points if lat_min <= p[0] <= lat_max and lon_min <= p[1] <= lon_max]


def _build_city_markers(city_list: List[Dict], bounds: Tuple[float, float, float, float] | None = None) -> List[dl.CircleMarker]:
    markers: List[dl.CircleMarker] = []
    for city in city_list:
        lat = city.get("lat")
        lon = city.get("lon")
        if lat is None or lon is None:
            continue
        if bounds:
            lon_min, lat_min, lon_max, lat_max = bounds
            if not (lat_min <= lat <= lat_max and lon_min <= lon <= lon_max):
                continue
        risk_val = city.get("risk", city.get("toxic_gas_risk", 0))
        markers.append(
            dl.CircleMarker(
                id={"type": "city-marker", "index": city.get("city", "City")},
                center=[lat, lon],
                radius=6,
                color="#facc15",
                fill=True,
                fillColor="#facc15",
                fillOpacity=0.85,
                children=dl.Tooltip(f"{city.get('city','City')} | Risk {risk_val}"),
            )
        )
    return markers


def build_layout(data: Dict) -> html.Div:
    combined = np.array(data.get("combined_hazard", [[0.0]]))
    gas = np.array(data.get("no2_layer", combined))
    so2 = np.array(data.get("so2_layer", combined))
    o3 = np.array(data.get("o3_layer", combined))
    smoke = np.array(data.get("smoke_anomaly", combined))
    dust = np.array(data.get("dust_anomaly", combined))
    recon = np.array(data.get("recon_anomaly", combined))
    anomaly_prob = np.array(data.get("anomaly_probability", combined))
    fused = np.array(data.get("fused_layer", combined))
    hazard_index_layer = np.array(data.get("hazard_index_layer", combined * 100))
    swath_points = data.get("swath_points", [])
    time_frames = data.get("time_frames") or []
    source_label = data.get("source_label", "")
    source_conf = data.get("source_confidence", 0.0)
    exposure = data.get("exposure", {})
    plume_paths = data.get("plume_paths", [])
    wind_field = data.get("wind_field", {})
    hazard_forecasts = data.get("hazard_forecasts", {})
    city_list = data.get("city_risks") or data.get("risk_table") or []
    source_ranked = data.get("source_ranked", [])
    orbits = data.get("orbits", {})
    hazard_events = data.get("hazard_events", [])
    satellite_status = data.get("satellite_status", [])
    stale_data = bool(data.get("stale", False))
    last_updated = data.get("last_updated") or datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")

    country_bounds = load_country_bounds(COUNTRY_GEOJSON)
    if not country_bounds:
        country_bounds = {
            "United States": (-125, 24, -66, 49),
            "China": (73, 18, 135, 53),
            "India": (68, 7, 97, 35),
            "Saudi Arabia": (34, 16, 56, 33),
            "Egypt": (24, 22, 36, 32),
            "Brazil": (-74, -34, -34, 6),
        }
    country_options = sorted(country_bounds.keys())
    default_country = "United States" if "United States" in country_bounds else country_options[0]

    mode_text = data.get("mode")
    if not mode_text:
        has_real = bool(list(Path("data/demo").glob("*.nc")) or list(Path("data/demo").glob("*.tif")))
        mode_text = "Satellite Data" if has_real else "Simulation"

    if not time_frames:
        default_offsets = [-72, -24, 0, 24, 48, 72]
        time_frames = [
            {"label": f"{'+' if off >= 0 else ''}{off}h", "grid": combined.tolist()}
            for off in default_offsets
        ]

    if source_ranked and isinstance(source_ranked[0], dict):
        source_ranked = [(item.get("source", "Unknown"), float(item.get("confidence", 0))) for item in source_ranked]

    default_idx = max(len(time_frames) // 2, 0)
    time_marks = {i: frame["label"] for i, frame in enumerate(time_frames)}

    now = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    sat_feeds = data.get("satellite_feeds") or [
        {"name": "Sentinel-5P", "detail": "NO2 / SO2", "update": now, "confidence": 0.86},
        {"name": "MODIS", "detail": "Wildfire Smoke", "update": now, "confidence": 0.81},
        {"name": "NOAA", "detail": "Dust Index", "update": now, "confidence": 0.79},
        {"name": "GOES", "detail": "Atmospheric Observation", "update": now, "confidence": 0.77},
        {"name": "Himawari", "detail": "Regional Monitoring", "update": now, "confidence": 0.74},
    ]
    status_rows = [
        html.Div(
            [
                html.Div(s.get("name", "Source"), className="source-item"),
                html.Div(f"Status: {s.get('status', '--')}", className="source-meta"),
                html.Div(f"Last update: {s.get('last_update', '--')}", className="source-meta"),
                html.Div(f"Events: {s.get('count', 0)}", className="source-meta"),
            ],
            className="status-item",
        )
        for s in (satellite_status or [])
    ]
    update_log = [
        html.Div(f"{s.get('name','Source')}: {s.get('last_update','--')}", className="source-meta")
        for s in (satellite_status or [])
    ]

    def heat_layer(grid: np.ndarray, color: str, layer_id: str, max_points: int = MAX_LAYER_POINTS) -> dl.LayerGroup:
        pts = _grid_to_heatmap_points(grid, max_points=max_points)
        return dl.LayerGroup(id=layer_id, children=_points_to_markers(pts, color))

    gas_layer = heat_layer(gas, color="#ef4444", layer_id="no2-layer")
    so2_layer = heat_layer(so2, color="#f59e0b", layer_id="so2-layer")
    o3_layer = heat_layer(o3, color="#38bdf8", layer_id="o3-layer")
    smoke_layer = heat_layer(smoke, color="#f97316", layer_id="smoke-layer")
    dust_layer = heat_layer(dust, color="#a855f7", layer_id="dust-layer")
    hazard_layer = heat_layer(hazard_index_layer / 100, color="#22c55e", layer_id="hazard-layer")
    chemical_layer = heat_layer(anomaly_prob, color="#a855f7", layer_id="chem-layer")
    time_layer = dl.LayerGroup(
        id="time-layer",
        children=_points_to_markers(_grid_to_heatmap_points(combined, max_points=MAX_TIME_POINTS), "#5dd5ff"),
    )
    hazard_event_layer = _build_hazard_event_layer(hazard_events, layer_id="hazard-events")

    swath_layer = dl.LayerGroup(
        [
            dl.CircleMarker(
                center=[p["lat"], p["lon"]],
                radius=4,
                color="#ffffff",
                fill=True,
                fillColor="#ffd166",
                fillOpacity=0.7,
            )
            for p in swath_points[:MAX_SWATH_POINTS]
        ]
    )

    cluster_pts = _grid_to_heatmap_points(combined, max_points=MAX_CLUSTER_POINTS)
    cluster_layer = dl.LayerGroup(
        id="cluster-layer",
        children=[
            dl.CircleMarker(
                center=[lat, lon],
                radius=4,
                color="#5dd5ff",
                fill=True,
                fillColor="#5dd5ff",
                fillOpacity=0.45,
                children=dl.Tooltip(f"Risk {val:.2f}"),
            )
            for lat, lon, val in cluster_pts
        ],
    )

    wind_layer = dl.LayerGroup(
        [
            dl.Polyline(
                positions=[
                    [lat, lon],
                    [lat + 0.35 * np.cos(np.radians(dir_)), lon + 0.35 * np.sin(np.radians(dir_))],
                ],
                color="#7dd3fc",
                weight=2,
                opacity=0.7,
            )
            for lat, lon, dir_ in zip(
                wind_field.get("lat", [])[:MAX_WIND_VECTORS],
                wind_field.get("lon", [])[:MAX_WIND_VECTORS],
                wind_field.get("dir", [])[:MAX_WIND_VECTORS],
            )
        ]
    )

    orbit_layer = dl.LayerGroup(
        [
            dl.Polyline(
                positions=[[pt["lat"], pt["lon"]] for pt in orbits.get("sentinel", [])],
                color="#7af3ff",
                weight=2,
                dashArray="5 5",
            ),
            dl.Polyline(
                positions=[[pt["lat"], pt["lon"]] for pt in orbits.get("modis", [])],
                color="#ff9ff3",
                weight=2,
                dashArray="4 4",
            ),
        ]
    )

    plume_origin = None
    plume_info = data.get("plume", {})
    if plume_info.get("trajectory"):
        plume_origin = plume_info["trajectory"][0]
    if plume_paths and not plume_origin:
        plume_origin = {"lat": plume_paths[0]["lat"], "lon": plume_paths[0]["lon"]}

    plume_positions = []
    if plume_origin:
        plume_positions.append([plume_origin["lat"], plume_origin["lon"]])
    plume_positions.extend([[p["lat"], p["lon"]] for p in plume_paths])
    plume_layer = dl.Polyline(id="plume-path", positions=plume_positions, color="#ff6b6b", weight=3, opacity=0.7)

    city_markers = []
    for city in city_list:
        lat = city.get("lat")
        lon = city.get("lon")
        if lat is None or lon is None:
            continue
        risk_val = city.get("risk", city.get("toxic_gas_risk", 0))
        city_markers.append(
            dl.CircleMarker(
                id={"type": "city-marker", "index": city.get("city", "City")},
                center=[lat, lon],
                radius=6,
                color="#facc15",
                fill=True,
                fillColor="#facc15",
                fillOpacity=0.85,
                children=dl.Tooltip(f"{city.get('city','City')} | Risk {risk_val}"),
            )
        )
    city_layer = dl.LayerGroup(id="city-layer", children=city_markers)

    cards = [
        ("Global Risk Index", f"{data.get('global_risk_index', round(float(combined.mean() * 100), 1)):.1f} / 100"),
        ("Max NO2", f"{gas.max():.2f}"),
        ("Max SO2", f"{so2.max():.2f}"),
        ("Max O3", f"{o3.max():.2f}"),
    ]

    city_ranked = sorted(
        city_list,
        key=lambda c: c.get("risk", c.get("toxic_gas_risk", 0)),
        reverse=True,
    )

    city_rows = [
        html.Div(
            [
                html.Div(item.get("city", "City"), className="city-name"),
                html.Div(f"Risk {item.get('risk', item.get('toxic_gas_risk', '--'))}", className="city-metric"),
                html.Div(f"Dominant {item.get('dominant', 'NO2')}", className="city-metric"),
            ],
            className="city-row",
        )
        for item in city_ranked[:10]
    ]

    hazard_heatmap = dcc.Graph(id="graph-hazard-heatmap", figure=heatmap("Combined Hazard Heatmap", combined), className="graph-card")
    fused_panel = dcc.Graph(id="graph-fused", figure=heatmap("Unified Atmospheric Analysis", fused), className="graph-card")
    hazard_index_fig = dcc.Graph(id="graph-hazard-index", figure=heatmap("Combined Hazard Index", hazard_index_layer / 100), className="graph-card")
    tox_panel = dcc.Graph(id="graph-tox", figure=heatmap("Atmospheric Toxicity (NO2 / SO2)", gas), className="graph-card")
    anomaly_panel = dcc.Graph(id="graph-anomaly", figure=heatmap("Pollution Anomaly Map", anomaly_prob), className="graph-card")
    smoke_panel = dcc.Graph(id="graph-smoke", figure=heatmap("Wildfire Smoke Spread", smoke), className="graph-card")
    dust_panel = dcc.Graph(id="graph-dust", figure=heatmap("Dust Storm Tracking", dust), className="graph-card")
    aerosol_panel = dcc.Graph(id="graph-aerosol", figure=heatmap("Aerosol Anomaly", recon), className="graph-card")
    twin_panel = dcc.Graph(id="graph-twin", figure=heatmap("Digital Twin Forecast (24h)", np.array(data.get("twin_forecast", combined))), className="graph-card")
    plume_fig = dcc.Graph(figure=plume_trajectory_plot(plume_info), className="graph-card")
    forecast_fig = dcc.Graph(id="graph-forecast", figure=forecast_plot(data.get("forecast", {})), className="graph-card")
    timeline_fig = dcc.Graph(id="graph-timeline", figure=timeline_plot(data.get("timeline", [])), className="graph-card")
    time_heatmap = dcc.Graph(id="time-heatmap", className="graph-card", figure=heatmap("Temporal View", combined))
    risk_trend_fig = dcc.Graph(id="graph-risk-trend", figure=trend_lines({"Global Risk": data.get("risk_trend", [])}), className="graph-card")
    trends = dcc.Graph(
        id="graph-trends",
        figure=trend_lines(
            {
                "Toxic Gas": np.linspace(0.3, 0.7, 40) + 0.05 * np.sin(np.linspace(0, 6, 40)),
                "Dust Storm": np.linspace(0.2, 0.6, 40),
                "Smoke": np.linspace(0.25, 0.55, 40),
            }
        ),
        className="graph-card",
    )

    forecast_panels = []
    for label in ("6h", "24h", "72h"):
        if label in hazard_forecasts:
            forecast_panels.append(
                dcc.Graph(figure=heatmap(f"Forecast {label}", np.array(hazard_forecasts[label])), className="graph-card")
            )

    time_slider = dcc.Slider(
        id="time-slider",
        min=0,
        max=max(len(time_frames) - 1, 0),
        step=1,
        value=default_idx,
        marks=time_marks if len(time_marks) <= 9 else None,
        tooltip={"placement": "bottom", "always_visible": False},
    )
    play_button = html.Button("Play", id="time-play", n_clicks=0, className="play-btn")
    play_state = dcc.Store(id="time-play-state", data=False)
    play_interval = dcc.Interval(id="time-interval", interval=1500, n_intervals=0, disabled=True)

    try:
        live_interval_ms = max(int(os.getenv("UI_REFRESH_MS", "3000")), 2000)
    except ValueError:
        live_interval_ms = 3000

    eta_text = "--"
    if plume_paths:
        eta_text = f"{plume_paths[0].get('horizon', '--')}h"

    exposure_est = exposure.get("estimated_population", exposure.get("exposed_population", "--"))
    exposure_high = exposure.get("high_exposure_population", exposure.get("high_risk_population", "--"))
    origin_text = plume_info.get("origin") or plume_info.get("origin_label") or "Unknown source"
    try:
        source_conf_display = f"{float(source_conf):.2f}"
    except (TypeError, ValueError):
        source_conf_display = str(source_conf)
    live_ok = any(s.get("status") == "OK" for s in (satellite_status or []))
    if stale_data:
        live_mode = "CACHED"
        live_class = "cached"
    elif live_ok:
        live_mode = "LIVE"
        live_class = "live"
    else:
        live_mode = "SIMULATION"
        live_class = "sim"

    navbar = html.Div(
        className="navbar",
        children=[
            html.Div("AERIS", className="navbar-logo"),
            html.Div(
                [
                    html.A("Dashboard", href="#dashboard", className="nav-link"),
                    html.A("Global Hazard Map", href="#global-map", className="nav-link"),
                    html.A("Live Hazards", href="#live-hazards", className="nav-link"),
                    html.A("Forecast", href="#forecast", className="nav-link"),
                    html.A("Satellite Feeds", href="#satellite-feeds", className="nav-link"),
                    html.A("City Risk", href="#city-risk", className="nav-link"),
                    html.A("Intel", href="#intel", className="nav-link"),
                    html.A("Reports", href="#reports", className="nav-link"),
                    html.A("API Access", href="#api-access", className="nav-link"),
                ],
                className="nav-links",
            ),
        ],
    )

    city_search_options = [{"label": name, "value": name} for name in sorted(CITY_LOOKUP.keys())]

    legend = html.Div(
        className="map-legend",
        children=[
            html.Div("Hazard Severity", className="legend-title"),
            html.Div([html.Span(className="legend-swatch safe"), html.Span("Safe 0-20")], className="legend-row"),
            html.Div([html.Span(className="legend-swatch elevated"), html.Span("Elevated 20-40")], className="legend-row"),
            html.Div([html.Span(className="legend-swatch dangerous"), html.Span("Dangerous 40-60")], className="legend-row"),
            html.Div([html.Span(className="legend-swatch critical"), html.Span("Critical 60-80")], className="legend-row"),
            html.Div([html.Span(className="legend-swatch extreme"), html.Span("Extreme 80-100")], className="legend-row"),
        ],
    )

    water_vapor = np.clip(0.6 * fused + 0.4 * smoke, 0, 1)
    infrared = np.clip(0.6 * smoke + 0.4 * dust, 0, 1)
    orbit_view = np.clip(0.5 * combined + 0.5 * anomaly_prob, 0, 1)

    water_vapor_fig = dcc.Graph(figure=heatmap("Water Vapor Map", water_vapor), className="graph-card")
    infrared_fig = dcc.Graph(figure=heatmap("Infrared Map", infrared), className="graph-card")
    orbit_fig = dcc.Graph(figure=heatmap("Earth Orbit View", orbit_view), className="graph-card")

    city_risk_rows = []
    for city in city_list:
        lat = city.get("lat")
        lon = city.get("lon")
        if lat is None or lon is None:
            continue
        i, j = _nearest_cell(lat, lon, gas.shape)
        vals = {
            "NO2": float(gas[i, j]),
            "SO2": float(so2[i, j]),
            "O3": float(o3[i, j]),
            "Dust": float(dust[i, j]),
            "Smoke": float(smoke[i, j]),
        }
        dominant = max(vals.items(), key=lambda x: x[1])[0]
        composite = city.get("risk", city.get("toxic_gas_risk", float(np.mean(list(vals.values())))))
        city_risk_rows.append(
            html.Div(
                [
                    html.Div(city.get("city", "City"), className="city-name"),
                    html.Div(f"Risk {composite:.2f}", className="city-metric"),
                    html.Div(f"NO2 {vals['NO2']:.2f}", className="city-metric"),
                    html.Div(f"SO2 {vals['SO2']:.2f}", className="city-metric"),
                    html.Div(f"O3 {vals['O3']:.2f}", className="city-metric"),
                    html.Div(f"Dust {vals['Dust']:.2f}", className="city-metric"),
                    html.Div(f"Smoke {vals['Smoke']:.2f}", className="city-metric"),
                    html.Div(f"Dominant {dominant}", className="city-metric"),
                ],
                className="city-row city-wide",
            )
        )

    dashboard_section = html.Div(
        className="section",
        children=[
            html.Div(
                className="hero",
                children=[
                    html.Div("Atmospheric Environmental Risk Intelligence System", className="subtitle"),
                    html.Div("Global atmospheric hazard monitoring, forecasting, and decision support.", className="tagline"),
                ],
            ),
            html.Div(
                className="top-grid",
                children=[
                    html.Div(
                        className="map-panel glass",
                        children=[
                            html.Div("Global Hazard Map", className="panel-title"),
                            html.Div(
                                className="timeline-controls",
                                children=[
                                    html.Div("Global Time Simulation", className="panel-subtitle"),
                                    time_slider,
                                    html.Div(
                                        [
                                            play_button,
                                            html.Div(id="time-label", className="time-label"),
                                        ],
                                        className="timeline-actions",
                                    ),
                                    html.Div(
                                        className="filter-row",
                                        children=[
                                            dcc.Checklist(
                                                id="country-filter",
                                                options=[{"label": "Filter by Country", "value": "on"}],
                                                value=[],
                                                className="filter-toggle",
                                            ),
                                            dcc.Dropdown(
                                                id="country-select",
                                                options=[{"label": c, "value": c} for c in country_options],
                                                value=default_country,
                                                clearable=False,
                                                className="city-dropdown",
                                            ),
                                        ],
                                    ),
                                    html.Div(
                                        className="search-row",
                                        children=[
                                            dcc.Dropdown(
                                                id="search-city",
                                                options=city_search_options,
                                                placeholder="Quick city search",
                                                className="city-dropdown",
                                            ),
                                            dcc.Input(
                                                id="search-city-text",
                                                type="text",
                                                placeholder="Type any city (global)",
                                                className="search-input",
                                            ),
                                            dcc.Input(
                                                id="search-location",
                                                type="text",
                                                placeholder="lat, lon (e.g. 24.71, 46.67)",
                                                className="search-input",
                                            ),
                                            dcc.Input(
                                                id="search-radius",
                                                type="number",
                                                value=500,
                                                min=50,
                                                max=5000,
                                                step=50,
                                                className="search-input",
                                            ),
                                            html.Button("Search", id="search-btn", className="play-btn"),
                                        ],
                                    ),
                                    html.Div(id="search-summary", className="list"),
                                ],
                            ),
                            dl.Map(
                                id="main-map",
                                center=[10, 20],
                                zoom=2,
                                preferCanvas=True,
                                children=[
                                    dl.LayersControl(
                                        [
                                            dl.BaseLayer(
                                                dl.TileLayer(url="https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png"),
                                                name="OSM",
                                                checked=True,
                                            ),
                                            dl.Overlay(gas_layer, name="NO2", checked=True),
                                            dl.Overlay(so2_layer, name="SO2", checked=False),
                                            dl.Overlay(o3_layer, name="O3", checked=False),
                                            dl.Overlay(dust_layer, name="Dust storms", checked=False),
                                            dl.Overlay(smoke_layer, name="Wildfire smoke", checked=True),
                                            dl.Overlay(chemical_layer, name="Chemical plume detection", checked=False),
                                            dl.Overlay(hazard_layer, name="Combined Hazard Index", checked=False),
                                            dl.Overlay(time_layer, name="Timeline Hazard", checked=False),
                                            dl.Overlay(swath_layer, name="Satellite Swath", checked=True),
                                            dl.Overlay(hazard_event_layer, name="Hazard Events", checked=True),
                                            dl.Overlay(cluster_layer, name="Hazard Clusters", checked=False),
                                            dl.Overlay(city_layer, name="City Risk Markers", checked=False),
                                            dl.Overlay(wind_layer, name="Wind Vectors", checked=False),
                                            dl.Overlay(plume_layer, name="Plume Trajectory", checked=True),
                                            dl.Overlay(orbit_layer, name="Satellite Orbits", checked=False),
                                            dl.Overlay(_build_satellite_grid(), name="Satellite Pass Grid", checked=False),
                                        ],
                                        position="topright",
                                    ),
                                ],
                                style={"height": "520px", "width": "100%", "borderRadius": "18px"},
                            ),
                            legend,
                            play_interval,
                            play_state,
                        ],
                    ),
                    html.Div(
                        className="stat-panel glass",
                        children=[
                            html.Div("Government Intelligence Panel", className="panel-title"),
                            html.Div(
                                [
                                    html.Div(
                                        [html.Div(title, className="stat-label"), html.Div(val, className="stat-value")],
                                        className="stat-card",
                                    )
                                    for title, val in cards
                                ],
                                className="stat-grid",
                            ),
                            html.Div("Top Hazardous Regions", className="panel-subtitle"),
                            html.Div(
                                [
                                    html.Div(
                                        f"{i+1}. {r['lat']:.1f} deg, {r['lon']:.1f} deg - Risk {r['risk']:.2f}"
                                    )
                                    for i, r in enumerate(data.get("top_regions", [])[:5])
                                ]
                                or [html.Div("No regions computed")],
                                className="list",
                            ),
                            html.Div("Active Events", className="panel-subtitle"),
                            html.Div(
                                [
                                    html.Div(f"{e['hazard']} at {e['location']} (risk {e['risk']})")
                                    for e in data.get("timeline", [])[:3]
                                ]
                                or [html.Div("No active events")],
                                className="list",
                            ),
                            html.Div("Satellite Data Mode", className="panel-subtitle"),
                            html.Div(
                                [
                                    html.Div(f"Mode: {mode_text}", className="mode-text"),
                                    html.Span(live_mode, className=f"live-badge {live_class}"),
                                ],
                                className="mode-row",
                            ),
                            html.Div("Last Updated", className="panel-subtitle"),
                            html.Div(str(last_updated), id="last-updated", className="list"),
                            html.Div("Hazard Formula", className="panel-subtitle"),
                            html.Div(data.get("hazard_formula", ""), className="list"),
                            html.Div("Local Zoom Analytics", className="panel-subtitle"),
                            html.Div(id="local-breakdown", className="list"),
                        ],
                    ),
                ],
            ),
            html.Div(
                className="mid-grid",
                children=[
                    html.Div(
                        className="glass alerts-panel",
                        children=[
                            html.Div("Live Alerts", className="panel-title"),
                            html.Div(_alert_items(data.get("alerts", [])), className="alerts-list"),
                        ],
                    ),
                    html.Div(
                        className="glass analysis-panel",
                        children=[
                            html.Div("AI Hazard Analysis", className="panel-title"),
                            html.Div(data.get("explanation", "No events detected"), className="analysis-text"),
                            html.Div(
                                [
                                    html.Div(f"Hazard: {data.get('timeline', [{}])[0].get('hazard', '--')}") if data.get("timeline") else html.Div("Hazard: --"),
                                    html.Div(f"Probable Source: {source_label} (confidence {source_conf_display})"),
                                    html.Div(f"Wind Direction: {plume_info.get('heading_deg', '--')} deg"),
                                    html.Div(f"Spread Speed: {plume_info.get('speed_kmh', '--')} km/h"),
                                    html.Div(f"Arrival ETA: {eta_text}"),
                                    html.Div(f"Affected Population: {exposure_est}"),
                                ],
                                className="analysis-meta",
                            ),
                            html.Div(
                                f"Prediction Confidence: {source_conf_display}",
                                className="confidence-badge",
                            ),
                            html.Div("Source Probabilities", className="panel-subtitle"),
                            html.Div(
                                [
                                    html.Div(
                                        [
                                            html.Span(name, className="source-item"),
                                            html.Div(
                                                className="confidence-bar",
                                                children=html.Div(
                                                    className="confidence-fill",
                                                    style={"width": f"{prob*100:.0f}%"},
                                                ),
                                            ),
                                            html.Span(f"{prob:.2f}", className="source-meta"),
                                        ],
                                        className="source-row",
                                    )
                                    for name, prob in source_ranked[:4]
                                ]
                                or [html.Div("No ranking available", className="source-meta")],
                            ),
                        ],
                    ),
                    html.Div(
                        className="glass feeds-panel",
                        children=[
                            html.Div("Live Satellite Feeds", className="panel-title"),
                            html.Div(
                                [
                                    html.Div(
                                        [
                                            html.Div(f"{feed['name']} ({feed['detail']})", className="source-item"),
                                            html.Div(f"Last update: {feed['update']}", className="source-meta"),
                                            html.Div(
                                                f"Confidence: {feed['confidence']:.2f}",
                                                className="source-meta",
                                            ),
                                            html.Div(className="coverage-preview"),
                                        ],
                                        className="feed-item",
                                    )
                                    for feed in sat_feeds
                                ],
                                className="list",
                            ),
                        ],
                    ),
                    html.Div(
                        className="glass status-panel",
                        children=[
                            html.Div("Satellite Data Status", className="panel-title"),
                            html.Div(
                                status_rows or [html.Div("No satellite status available")],
                                className="list",
                            ),
                            html.Div("Feed Update Log", className="panel-subtitle"),
                            html.Div(update_log or [html.Div("No update log available")], className="list"),
                        ],
                    ),
                    html.Div(
                        className="glass cities-panel",
                        children=[
                            html.Div("Top 10 Toxic Cities Today", className="panel-title"),
                            html.Div(city_rows or [html.Div("No city data")], className="city-table"),
                        ],
                    ),
                    html.Div(
                        className="glass exposure-panel",
                        children=[
                            html.Div("Population Exposure Model", className="panel-title"),
                            html.Div(
                                [
                                    html.Div(f"Estimated exposed: {exposure_est}"),
                                    html.Div(f"High exposure: {exposure_high}"),
                                    html.Div("Cities at risk: " + ", ".join([c.get("city", "") for c in city_ranked[:3]]) if city_ranked else "Cities at risk: --"),
                                ],
                                className="analysis-meta",
                            ),
                        ],
                    ),
                    html.Div(
                        className="glass country-panel",
                        children=[
                            html.Div("Country Risk Monitor", className="panel-title"),
                            html.Div(id="country-summary", className="analysis-meta"),
                        ],
                    ),
                    html.Div(
                        className="glass countries-panel",
                        children=[
                            html.Div("Global Country Risk", className="panel-title"),
                            html.Div(id="country-risk-table", className="list"),
                        ],
                    ),
                    html.Div(
                        className="glass city-detail-panel",
                        children=[
                            html.Div("City Risk Detail", className="panel-title"),
                            dcc.Dropdown(
                                id="city-select",
                                options=[
                                    {"label": c.get("city", f"City{i}"), "value": c.get("city", f"City{i}")}
                                    for i, c in enumerate(city_list)
                                ],
                                value=city_list[0]["city"] if city_list else None,
                                clearable=False,
                                className="city-dropdown",
                            ),
                            html.Div(id="city-detail", className="analysis-meta"),
                        ],
                    ),
                ],
            ),
            html.Div(
                className="vis-grid",
                children=[
                    hazard_heatmap,
                    fused_panel,
                    hazard_index_fig,
                    tox_panel,
                    anomaly_panel,
                    smoke_panel,
                    dust_panel,
                    aerosol_panel,
                    twin_panel,
                    plume_fig,
                    forecast_fig,
                    timeline_fig,
                    time_heatmap,
                    risk_trend_fig,
                    trends,
                    *forecast_panels,
                ],
            ),
        ],
    )

    hazard_cards = [
        html.Div(
            [
                html.Div(event.get("hazard", "Atmospheric Hazard"), className="hazard-title"),
                html.Div(f"Location: {event.get('location', '--')}", className="hazard-meta"),
                html.Div(f"Timestamp: {event.get('timestamp', '--')}", className="hazard-meta"),
                html.Div(f"Risk: {event.get('risk', '--')}", className="hazard-meta"),
                html.Div(f"Origin: {origin_text}", className="hazard-meta"),
                html.Div(f"Probable Source: {source_label} (conf {source_conf_display})", className="hazard-meta"),
                html.Div(f"Wind: {plume_info.get('heading_deg', '--')}°", className="hazard-meta"),
                html.Div(f"Spread Speed: {plume_info.get('speed_kmh', '--')} km/h", className="hazard-meta"),
                html.Div(f"ETA: {eta_text}", className="hazard-meta"),
                html.Div(f"Affected Population: {exposure_est}", className="hazard-meta"),
            ],
            className="hazard-card",
        )
        for event in data.get("timeline", [])[:8]
    ]

    live_hazards_section = html.Div(
        className="section",
        children=[
            html.Div("Live Hazard Intelligence", className="panel-title"),
            html.Div("Active Hazard Summary", className="panel-subtitle"),
            html.Div(
                [html.Div(f"{e['hazard']} at {e['location']} (risk {e['risk']})") for e in data.get("timeline", [])[:8]]
                or [html.Div("No active events")],
                className="list",
            ),
            html.Div("Live Hazard Details", className="panel-subtitle"),
            html.Div(hazard_cards or [html.Div("No hazard details available")], className="hazard-grid"),
            html.Div(
                [
                    html.Div(f"Probable Source: {source_label} (confidence {source_conf_display})"),
                    html.Div(f"Wind Direction: {plume_info.get('heading_deg', '--')} deg"),
                    html.Div(f"Spread Speed: {plume_info.get('speed_kmh', '--')} km/h"),
                    html.Div(f"Estimated Arrival ETA: {eta_text}"),
                    html.Div(f"Affected Population: {exposure_est}"),
                ],
                className="analysis-meta",
            ),
            html.Div(className="vis-grid", children=[timeline_fig, risk_trend_fig, plume_fig]),
        ],
    )

    global_hazard_events_layer = _build_hazard_event_layer(hazard_events, layer_id="global-hazard-events")
    global_hazard_layer = dl.LayerGroup(
        id="global-hazard-layer",
        children=_points_to_markers(_grid_to_heatmap_points(hazard_index_layer / 100, max_points=MAX_LAYER_POINTS), "#22c55e"),
    )
    global_country_layer = dl.LayerGroup(id="global-country-layer", children=[])
    global_plume_layer = dl.Polyline(id="global-plume-path", positions=plume_positions, color="#ff6b6b", weight=3, opacity=0.7)
    global_wind_layer = dl.LayerGroup(
        id="global-wind-layer",
        children=[
            dl.Polyline(
                positions=[
                    [lat, lon],
                    [lat + 0.35 * np.cos(np.radians(dir_)), lon + 0.35 * np.sin(np.radians(dir_))],
                ],
                color="#7dd3fc",
                weight=2,
                opacity=0.7,
            )
            for lat, lon, dir_ in zip(
                wind_field.get("lat", [])[:MAX_WIND_VECTORS],
                wind_field.get("lon", [])[:MAX_WIND_VECTORS],
                wind_field.get("dir", [])[:MAX_WIND_VECTORS],
            )
        ],
    )

    global_map_section = html.Div(
        className="section",
        children=[
            html.Div("Global Hazard Map", className="panel-title"),
            html.Div("Live hazard layers and event markers", className="panel-subtitle"),
            dl.Map(
                id="global-map",
                center=[10, 20],
                zoom=2,
                preferCanvas=True,
                children=[
                    dl.LayersControl(
                        [
                            dl.BaseLayer(
                                dl.TileLayer(url="https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png"),
                                name="OSM",
                                checked=True,
                            ),
                            dl.Overlay(global_hazard_layer, name="Hazard Heatmap", checked=True),
                            dl.Overlay(global_hazard_events_layer, name="Hazard Events", checked=True),
                            dl.Overlay(global_country_layer, name="Country Risk Markers", checked=False),
                            dl.Overlay(global_wind_layer, name="Wind Vectors", checked=False),
                            dl.Overlay(global_plume_layer, name="Plume Path", checked=True),
                        ],
                        position="topright",
                    )
                ],
                style={"height": "620px", "width": "100%", "borderRadius": "18px"},
            ),
            legend,
        ],
    )

    forecast_section = html.Div(
        className="section",
        children=[
            html.Div("Forecast Center", className="panel-title"),
            html.Div("Digital Twin Forecast and Plume Trajectory", className="panel-subtitle"),
            html.Div(className="vis-grid", children=[forecast_fig, twin_panel, plume_fig, *forecast_panels]),
        ],
    )

    satellite_section = html.Div(
        className="section",
        children=[
            html.Div("Satellite Feeds", className="panel-title"),
            html.Div("Water Vapor, Infrared, and Orbit Monitoring", className="panel-subtitle"),
            html.Div(
                className="list",
                children=[
                    html.Div(f"{feed['name']} ({feed['detail']}) - last update {feed['update']} - conf {feed['confidence']:.2f}")
                    for feed in sat_feeds
                ],
            ),
            html.Div(className="vis-grid", children=[water_vapor_fig, infrared_fig, orbit_fig]),
        ],
    )

    city_risk_section = html.Div(
        className="section",
        children=[
            html.Div("City Risk Intelligence", className="panel-title"),
            html.Div("Chemical breakdown by city (NO2, SO2, O3, Dust, Smoke)", className="panel-subtitle"),
            html.Div(
                className="search-row city-search-row",
                children=[
                    dcc.Input(
                        id="city-risk-query",
                        type="text",
                        placeholder="Add any city (global)",
                        className="search-input",
                    ),
                    html.Button("Add City", id="city-risk-add", className="play-btn"),
                ],
            ),
            html.Div(id="city-risk-status", className="list"),
            html.Div(id="city-risk-table", className="city-table"),
        ],
    )

    intel_section = html.Div(
        className="section",
        children=[
            html.Div("Intel Command Center", className="panel-title"),
            html.Div("City weather, air chemistry, and risk forecast", className="panel-subtitle"),
            html.Div(
                className="glass intel-panel",
                children=[
                    html.Div("City Intelligence Search", className="panel-title"),
                    html.Div(
                        className="search-row",
                        children=[
                            dcc.Input(
                                id="intel-query",
                                type="text",
                                placeholder="Type a city name (e.g., Lahore)",
                                className="search-input",
                            ),
                            html.Button("Analyze", id="intel-search-btn", className="play-btn"),
                        ],
                    ),
                    html.Div(id="intel-status", className="list"),
                    dl.Map(
                        id="intel-map",
                        center=[30, 70],
                        zoom=4,
                        preferCanvas=True,
                        children=[
                            dl.TileLayer(url="https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png"),
                            dl.LayerGroup(id="intel-marker-layer"),
                        ],
                        style={"height": "420px", "width": "100%", "borderRadius": "18px"},
                    ),
                ],
            ),
            html.Div(
                className="intel-grid",
                children=[
                    html.Div(
                        className="glass intel-card",
                        children=[
                            html.Div("Weather & Wind", className="panel-title"),
                            html.Div(id="intel-weather", className="list"),
                        ],
                    ),
                    html.Div(
                        className="glass intel-card",
                        children=[
                            html.Div("Air Chemistry", className="panel-title"),
                            html.Div(id="intel-chemistry", className="list"),
                        ],
                    ),
                    html.Div(
                        className="glass intel-card",
                        children=[
                            html.Div("Risk Forecast", className="panel-title"),
                            html.Div(id="intel-forecast", className="list"),
                        ],
                    ),
                    html.Div(
                        className="glass intel-card",
                        children=[
                            html.Div("Health & Controls", className="panel-title"),
                            html.Div(id="intel-health", className="list"),
                        ],
                    ),
                    html.Div(
                        className="glass intel-card",
                        children=[
                            html.Div("Rain Outlook", className="panel-title"),
                            html.Div(id="intel-rain", className="list"),
                        ],
                    ),
                    html.Div(
                        className="glass intel-card",
                        children=[
                            html.Div("Wildfire Risk", className="panel-title"),
                            html.Div(id="intel-wildfire", className="list"),
                        ],
                    ),
                    html.Div(
                        className="glass intel-card",
                        children=[
                            html.Div("Model Status", className="panel-title"),
                            html.Div(id="intel-model-status", className="list"),
                        ],
                    ),
                ],
            ),
        ],
    )

    report_summary = [
        html.Div(f"Global Risk Index: {data.get('global_risk_index', '--')}"),
        html.Div(f"Mode: {mode_text}"),
        html.Div(f"Last Updated: {last_updated}"),
        html.Div(f"Active Alerts: {len(data.get('alerts', []))}"),
        html.Div(f"Top Regions: {len(data.get('top_regions', []))}"),
        html.Div(f"Probable Source: {source_label} (conf {source_conf_display})"),
    ]

    reports_section = html.Div(
        className="section",
        children=[
            html.Div("Global Hazard Report", className="panel-title"),
            html.Div(
                report_summary,
                className="analysis-meta",
            ),
            html.Div("Key Findings", className="panel-subtitle"),
            html.Div(
                [
                    html.Div(f"{e.get('hazard', 'Event')} at {e.get('location', '--')} (risk {e.get('risk', '--')})")
                    for e in data.get("timeline", [])[:5]
                ]
                or [html.Div("No active events")],
                className="list",
            ),
            html.Button("Download Report", id="download-report", className="play-btn"),
            html.Div(className="vis-grid", children=[hazard_heatmap, timeline_fig, risk_trend_fig]),
        ],
    )

    api_section = html.Div(
        className="section",
        children=[
            html.Div("API Access", className="panel-title"),
            html.Div("Integrate AERIS outputs via REST API", className="panel-subtitle"),
            html.Div("Base URL: http://127.0.0.1:8000", className="source-meta"),
            html.Pre(
                "/api/hazard/live\n/api/hazard/forecast\n/api/hazard/events\n/api/city-risk\n/api/country-risk\n/api/wildfire/live\n/api/pollution/latest\n/api/alerts/live",
                className="code-block",
            ),
            html.Pre("curl http://127.0.0.1:8000/api/hazard/live", className="code-block"),
            html.Div("Start API server: uvicorn api.server:app --reload", className="source-meta"),
        ],
    )

    return html.Div(
        className="page",
        children=[
            dcc.Location(id="url", refresh=False),
            dcc.Store(id="country-bounds", data=country_bounds),
            dcc.Store(id="live-data", data=data),
            dcc.Store(id="search-filter", data={}),
            dcc.Store(id="intel-data", data={}),
            dcc.Store(id="city-risk-extra", data=[]),
            dcc.Store(id="live-data-mtime", data=0),
            dcc.Interval(id="live-interval", interval=live_interval_ms, n_intervals=0),
            navbar,
            html.Div(id="section-dashboard", children=dashboard_section),
            html.Div(id="section-global-map", children=global_map_section, style={"display": "none"}),
            html.Div(id="section-live", children=live_hazards_section, style={"display": "none"}),
            html.Div(id="section-forecast", children=forecast_section, style={"display": "none"}),
            html.Div(id="section-satellite", children=satellite_section, style={"display": "none"}),
            html.Div(id="section-city", children=city_risk_section, style={"display": "none"}),
            html.Div(id="section-intel", children=intel_section, style={"display": "none"}),
            html.Div(id="section-reports", children=reports_section, style={"display": "none"}),
            html.Div(id="section-api", children=api_section, style={"display": "none"}),
            dcc.Download(id="report-download"),
        ],
    )


def run_dashboard(data: Dict, port: int = 8050) -> None:
    app: Dash = dash.Dash(
        __name__,
        title="AERIS - Atmospheric Environmental Risk Intelligence",
        suppress_callback_exceptions=True,
        assets_folder=str(Path(__file__).parent / "assets"),
    )
    app.layout = build_layout(data)

    @app.callback(
        Output("section-dashboard", "style"),
        Output("section-global-map", "style"),
        Output("section-live", "style"),
        Output("section-forecast", "style"),
        Output("section-satellite", "style"),
        Output("section-city", "style"),
        Output("section-intel", "style"),
        Output("section-reports", "style"),
        Output("section-api", "style"),
        Input("url", "hash"),
    )
    def switch_section(hash_value):
        page = (hash_value or "#dashboard").lstrip("#")
        return (
            _section_style(page, "dashboard"),
            _section_style(page, "global-map"),
            _section_style(page, "live-hazards"),
            _section_style(page, "forecast"),
            _section_style(page, "satellite-feeds"),
            _section_style(page, "city-risk"),
            _section_style(page, "intel"),
            _section_style(page, "reports"),
            _section_style(page, "api-access"),
        )

    @app.callback(
        Output("live-data", "data"),
        Output("live-data-mtime", "data"),
        Input("live-interval", "n_intervals"),
        State("live-data-mtime", "data"),
    )
    def refresh_live_data(_, last_mtime):
        path = Path("data/demo/demo_result.json")
        if not path.exists():
            return dash.no_update, dash.no_update
        try:
            mtime = path.stat().st_mtime
        except OSError:
            return dash.no_update, dash.no_update
        if last_mtime and mtime <= float(last_mtime):
            return dash.no_update, dash.no_update
        try:
            payload = json.loads(path.read_text())
            return payload, mtime
        except Exception:
            return dash.no_update, dash.no_update

    @app.callback(
        Output("last-updated", "children"),
        Input("live-data", "data"),
    )
    def update_last_updated(live_data):
        if not live_data:
            return "--"
        return live_data.get("last_updated") or "--"

    @app.callback(
        Output("search-filter", "data"),
        Output("search-summary", "children"),
        Input("search-btn", "n_clicks"),
        Input("search-city", "value"),
        State("search-city-text", "value"),
        State("search-location", "value"),
        State("search-radius", "value"),
        State("live-data", "data"),
        prevent_initial_call=True,
    )
    def update_search_filter(_, city_name, city_text, location_value, radius_value, live_data):
        center = None
        if city_name and city_name in CITY_LOOKUP:
            center = CITY_LOOKUP[city_name]
        if center is None and city_text:
            geo = geocode_city(city_text)
            if geo:
                center = (geo["lat"], geo["lon"])
        if center is None:
            center = _parse_latlon(location_value)
        if center is None:
            return dash.no_update, "Enter a valid lat, lon or select a city."
        radius = float(radius_value or 500)
        current = live_data or data
        events = current.get("hazard_events", [])
        filtered = _filter_events_by_radius(events, center, radius)
        summary = [
            html.Div(f"Search center: {center[0]:.2f}, {center[1]:.2f} | radius {radius:.0f} km"),
            html.Div(f"Matches: {len(filtered)}"),
        ]
        summary.extend(
            html.Div(f"{e.get('hazard_type','--')} ({e.get('intensity',0):.2f}) - {e.get('source','--')}")
            for e in filtered[:5]
        )
        return {"lat": center[0], "lon": center[1], "radius_km": radius}, summary

    @app.callback(
        Output("city-risk-extra", "data"),
        Output("city-risk-status", "children"),
        Input("city-risk-add", "n_clicks"),
        State("city-risk-query", "value"),
        State("city-risk-extra", "data"),
        prevent_initial_call=True,
    )
    def add_city_risk(_, query, extra):
        if not query:
            return dash.no_update, [html.Div("Enter a city name to add.")]
        geo = geocode_city(query)
        if not geo:
            return dash.no_update, [html.Div("City not found. Check spelling.")]
        extra_list = list(extra or [])
        extra_list.append({"city": geo["name"], "lat": geo["lat"], "lon": geo["lon"]})
        status = [
            html.Div(f"Added: {geo['name']}"),
            html.Div(f"Coords: {geo['lat']:.3f}, {geo['lon']:.3f}"),
        ]
        return extra_list, status

    @app.callback(
        Output("city-risk-table", "children"),
        Input("live-data", "data"),
        Input("city-risk-extra", "data"),
    )
    def update_city_table(live_data, extra):
        current = live_data or data
        hazard_index = np.array(current.get("hazard_index_layer", current.get("combined_hazard", [[0.0]])))
        gas = np.array(current.get("no2_layer", hazard_index))
        so2 = np.array(current.get("so2_layer", hazard_index))
        o3 = np.array(current.get("o3_layer", hazard_index))
        dust = np.array(current.get("dust_anomaly", hazard_index))
        smoke = np.array(current.get("smoke_anomaly", hazard_index))
        base = current.get("city_risks") or current.get("risk_table") or []
        entries = _merge_city_entries(base, extra or [])
        rows = _build_city_rows(entries, hazard_index, gas, so2, o3, dust, smoke)
        return rows or [html.Div("No city data")]

    @app.callback(
        Output("city-select", "options"),
        Input("live-data", "data"),
        Input("city-risk-extra", "data"),
    )
    def update_city_options(live_data, extra):
        current = live_data or data
        base = current.get("city_risks") or current.get("risk_table") or []
        entries = _merge_city_entries(base, extra or [])
        return [{"label": c.get("city", "City"), "value": c.get("city", "City")} for c in entries]

    @app.callback(
        Output("time-heatmap", "figure"),
        Output("time-layer", "children"),
        Output("time-label", "children"),
        Output("no2-layer", "children"),
        Output("so2-layer", "children"),
        Output("o3-layer", "children"),
        Output("dust-layer", "children"),
        Output("smoke-layer", "children"),
        Output("hazard-layer", "children"),
        Output("chem-layer", "children"),
        Output("cluster-layer", "children"),
        Output("city-layer", "children"),
        Output("hazard-events", "children"),
        Input("time-slider", "value"),
        Input("live-data", "data"),
        Input("search-filter", "data"),
        State("country-filter", "value"),
        State("country-select", "value"),
        State("country-bounds", "data"),
        State("city-risk-extra", "data"),
    )
    def update_time_heatmap(idx, live_data, search_filter, country_filter, country_name, bounds_data, extra_cities):
        current = live_data or data
        frames = current.get("time_frames", [])
        base_combined = np.array(current.get("combined_hazard", [[0.0]]))
        base_no2 = np.array(current.get("no2_layer", base_combined))
        base_so2 = np.array(current.get("so2_layer", base_combined))
        base_o3 = np.array(current.get("o3_layer", base_combined))
        base_dust = np.array(current.get("dust_anomaly", base_combined))
        base_smoke = np.array(current.get("smoke_anomaly", base_combined))
        base_hazard = np.array(current.get("hazard_index_layer", base_combined * 100)) / 100
        base_chem = np.array(current.get("anomaly_probability", base_combined))

        bounds = None
        if country_filter and "on" in country_filter:
            bounds = (bounds_data or {}).get(country_name)

        hazard_events = current.get("hazard_events", [])
        if search_filter and search_filter.get("lat") is not None:
            center = (search_filter["lat"], search_filter["lon"])
            radius = float(search_filter.get("radius_km", 500))
            hazard_events = _filter_events_by_radius(hazard_events, center, radius)
        hazard_event_markers = _build_hazard_event_layer(hazard_events).children

        if not frames:
            points = _grid_to_heatmap_points(base_combined, max_points=MAX_TIME_POINTS)
            if bounds:
                points = _filter_points_by_bounds(points, bounds)
            return (
                heatmap("Temporal View", base_combined),
                _points_to_markers(points, "#5dd5ff"),
                "Time: Now",
                _points_to_markers(_filter_points_by_bounds(_grid_to_heatmap_points(base_no2, max_points=MAX_LAYER_POINTS), bounds) if bounds else _grid_to_heatmap_points(base_no2, max_points=MAX_LAYER_POINTS), "#ef4444"),
                _points_to_markers(_filter_points_by_bounds(_grid_to_heatmap_points(base_so2, max_points=MAX_LAYER_POINTS), bounds) if bounds else _grid_to_heatmap_points(base_so2, max_points=MAX_LAYER_POINTS), "#f59e0b"),
                _points_to_markers(_filter_points_by_bounds(_grid_to_heatmap_points(base_o3, max_points=MAX_LAYER_POINTS), bounds) if bounds else _grid_to_heatmap_points(base_o3, max_points=MAX_LAYER_POINTS), "#38bdf8"),
                _points_to_markers(_filter_points_by_bounds(_grid_to_heatmap_points(base_dust, max_points=MAX_LAYER_POINTS), bounds) if bounds else _grid_to_heatmap_points(base_dust, max_points=MAX_LAYER_POINTS), "#a855f7"),
                _points_to_markers(_filter_points_by_bounds(_grid_to_heatmap_points(base_smoke, max_points=MAX_LAYER_POINTS), bounds) if bounds else _grid_to_heatmap_points(base_smoke, max_points=MAX_LAYER_POINTS), "#f97316"),
                _points_to_markers(_filter_points_by_bounds(_grid_to_heatmap_points(base_hazard, max_points=MAX_LAYER_POINTS), bounds) if bounds else _grid_to_heatmap_points(base_hazard, max_points=MAX_LAYER_POINTS), "#22c55e"),
                _points_to_markers(_filter_points_by_bounds(_grid_to_heatmap_points(base_chem, max_points=MAX_LAYER_POINTS), bounds) if bounds else _grid_to_heatmap_points(base_chem, max_points=MAX_LAYER_POINTS), "#a855f7"),
                _points_to_markers(_filter_points_by_bounds(_grid_to_heatmap_points(base_combined, max_points=MAX_CLUSTER_POINTS), bounds) if bounds else _grid_to_heatmap_points(base_combined, max_points=MAX_CLUSTER_POINTS), "#5dd5ff"),
                _build_city_markers(_merge_city_entries(current.get("city_risks") or current.get("risk_table") or [], extra_cities or []), bounds),
                hazard_event_markers,
            )
        idx = int(idx or 0)
        frame = frames[min(max(idx, 0), len(frames) - 1)]
        grid = np.array(frame["grid"])
        points = _grid_to_heatmap_points(grid, max_points=MAX_TIME_POINTS)
        if bounds:
            points = _filter_points_by_bounds(points, bounds)
        base_mean = float(base_combined.mean()) if base_combined.size else 0.0
        frame_mean = float(grid.mean()) if grid.size else 0.0
        factor = 1.0
        if base_mean > 1e-6:
            factor = frame_mean / base_mean
        factor = min(max(factor, 0.5), 1.5)

        def scale_points(arr: np.ndarray) -> List[List[float]]:
            scaled = np.clip(arr * factor, 0, 1)
            return _grid_to_heatmap_points(scaled, max_points=MAX_LAYER_POINTS)

        return (
            heatmap(f"Temporal View {frame['label']}", grid),
            _points_to_markers(points, "#5dd5ff"),
            f"Time: {frame['label']}",
            _points_to_markers(_filter_points_by_bounds(scale_points(base_no2), bounds) if bounds else scale_points(base_no2), "#ef4444"),
            _points_to_markers(_filter_points_by_bounds(scale_points(base_so2), bounds) if bounds else scale_points(base_so2), "#f59e0b"),
            _points_to_markers(_filter_points_by_bounds(scale_points(base_o3), bounds) if bounds else scale_points(base_o3), "#38bdf8"),
            _points_to_markers(_filter_points_by_bounds(scale_points(base_dust), bounds) if bounds else scale_points(base_dust), "#a855f7"),
            _points_to_markers(_filter_points_by_bounds(scale_points(base_smoke), bounds) if bounds else scale_points(base_smoke), "#f97316"),
            _points_to_markers(_filter_points_by_bounds(scale_points(base_hazard), bounds) if bounds else scale_points(base_hazard), "#22c55e"),
            _points_to_markers(_filter_points_by_bounds(scale_points(base_chem), bounds) if bounds else scale_points(base_chem), "#a855f7"),
            _points_to_markers(_filter_points_by_bounds(_grid_to_heatmap_points(base_combined, max_points=MAX_CLUSTER_POINTS), bounds) if bounds else _grid_to_heatmap_points(base_combined, max_points=MAX_CLUSTER_POINTS), "#5dd5ff"),
            _build_city_markers(_merge_city_entries(current.get("city_risks") or current.get("risk_table") or [], extra_cities or []), bounds),
            hazard_event_markers,
        )

    @app.callback(
        Output("graph-hazard-heatmap", "figure"),
        Output("graph-fused", "figure"),
        Output("graph-hazard-index", "figure"),
        Output("graph-tox", "figure"),
        Output("graph-anomaly", "figure"),
        Output("graph-smoke", "figure"),
        Output("graph-dust", "figure"),
        Output("graph-aerosol", "figure"),
        Output("graph-twin", "figure"),
        Output("graph-forecast", "figure"),
        Output("graph-timeline", "figure"),
        Output("graph-risk-trend", "figure"),
        Output("graph-trends", "figure"),
        Input("live-data", "data"),
    )
    def refresh_graphs(live_data):
        current = live_data or data
        hazard_index_layer = np.array(current.get("hazard_index_layer", current.get("combined_hazard", [[0.0]])))
        combined = np.array(current.get("combined_hazard", hazard_index_layer / 100))
        fused = np.array(current.get("fused_layer", combined))
        gas = np.array(current.get("no2_layer", hazard_index_layer))
        smoke = np.array(current.get("smoke_anomaly", hazard_index_layer))
        dust = np.array(current.get("dust_anomaly", hazard_index_layer))
        recon = np.array(current.get("recon_anomaly", hazard_index_layer))
        anomaly_prob = np.array(current.get("anomaly_probability", hazard_index_layer))
        twin = np.array(current.get("twin_forecast", combined))
        forecast = current.get("forecast", {})
        timeline = current.get("timeline", [])
        risk_trend = current.get("risk_trend", [])
        trends_fig = trend_lines(
            {
                "Toxic Gas": risk_trend or np.linspace(0.3, 0.7, 40).tolist(),
                "Dust": risk_trend or np.linspace(0.2, 0.6, 40).tolist(),
                "Smoke": risk_trend or np.linspace(0.25, 0.55, 40).tolist(),
            }
        )
        return (
            heatmap("Combined Hazard Heatmap", combined),
            heatmap("Unified Atmospheric Analysis", fused),
            heatmap("Combined Hazard Index", hazard_index_layer / 100),
            heatmap("Atmospheric Toxicity (NO2 / SO2)", gas),
            heatmap("Pollution Anomaly Map", anomaly_prob),
            heatmap("Wildfire Smoke Spread", smoke),
            heatmap("Dust Storm Tracking", dust),
            heatmap("Aerosol Anomaly", recon),
            heatmap("Digital Twin Forecast (24h)", twin),
            forecast_plot(forecast),
            timeline_plot(timeline),
            trend_lines({"Global Risk": risk_trend}),
            trends_fig,
        )

    @app.callback(
        Output("local-breakdown", "children"),
        Input("main-map", "zoom"),
        State("live-data", "data"),
    )
    def local_breakdown(zoom, live_data):
        current = live_data or data
        if zoom is None or zoom < 8:
            return "Zoom in to see city-level pollutant breakdown."
        city = (current.get("city_risks") or current.get("risk_table") or [{}])[0]
        if not city:
            return "No city data."
        if "risk" in city:
            return f"{city.get('city','City')}: Composite Risk {city['risk']}"
        return (
            f"{city.get('city','City')}: NO2 {city.get('toxic_gas_risk','--')} | "
            f"Dust {city.get('dust_storm_risk','--')} | Industrial {city.get('industrial_emission_risk','--')}"
        )

    @app.callback(
        Output("time-play-state", "data"),
        Input("time-play", "n_clicks"),
        prevent_initial_call=True,
    )
    def toggle_play(n):
        return bool(n % 2 == 1)

    @app.callback(
        Output("time-interval", "disabled"),
        Input("time-play-state", "data"),
    )
    def toggle_interval(play):
        return not play

    @app.callback(
        Output("time-slider", "value"),
        Input("time-interval", "n_intervals"),
        Input("time-play-state", "data"),
        Input("time-slider", "value"),
        State("live-data", "data"),
    )
    def advance_time(n, play, current, live_data):
        current_data = live_data or data
        frames = current_data.get("time_frames", [])
        if not play or not frames:
            return current
        next_val = ((current or 0) + 1) % len(frames)
        return next_val

    @app.callback(
        Output("plume-path", "positions"),
        Input("time-slider", "value"),
        State("live-data", "data"),
    )
    def update_plume_path(idx, live_data):
        current = live_data or data
        paths = current.get("plume_paths", [])
        if not paths:
            return []
        total = len(paths)
        if total == 0:
            return []
        fraction = (idx or 0) / max(len(current.get("time_frames", [])) - 1, 1)
        end = max(2, int(1 + fraction * total))
        positions = [[paths[0]["lat"], paths[0]["lon"]]] + [[p["lat"], p["lon"]] for p in paths[:end]]
        return positions

    @app.callback(
        Output("global-hazard-layer", "children"),
        Output("global-hazard-events", "children"),
        Output("global-country-layer", "children"),
        Output("global-wind-layer", "children"),
        Output("global-plume-path", "positions"),
        Input("live-data", "data"),
        Input("time-slider", "value"),
        Input("search-filter", "data"),
        State("country-bounds", "data"),
    )
    def update_global_map(live_data, idx, search_filter, bounds_data):
        current = live_data or data
        hazard_idx = np.array(current.get("hazard_index_layer", current.get("combined_hazard", [[0.0]]))) / 100
        hazard_markers = _points_to_markers(
            _grid_to_heatmap_points(hazard_idx, max_points=MAX_LAYER_POINTS),
            "#22c55e",
        )
        hazard_events = current.get("hazard_events", [])
        if search_filter and search_filter.get("lat") is not None:
            center = (search_filter["lat"], search_filter["lon"])
            radius = float(search_filter.get("radius_km", 500))
            hazard_events = _filter_events_by_radius(hazard_events, center, radius)
        event_children = _build_hazard_event_layer(hazard_events, layer_id="global-hazard-events").children
        country_bounds = bounds_data or {}
        country_rows = []
        if country_bounds:
            pollutants = {
                "NO2": np.array(current.get("no2_layer", hazard_idx)),
                "SO2": np.array(current.get("so2_layer", hazard_idx)),
                "O3": np.array(current.get("o3_layer", hazard_idx)),
                "Dust": np.array(current.get("dust_anomaly", hazard_idx)),
                "Smoke": np.array(current.get("smoke_anomaly", hazard_idx)),
            }
            fire_points = current.get("fire_points", [])
            for name, bounds in country_bounds.items():
                summary = get_country_hazard_summary(name, hazard_idx * 100, pollutants, fire_points, country_bounds)
                summary["bounds"] = bounds
                country_rows.append(summary)
            country_rows.sort(key=lambda r: r.get("hazard_score", 0), reverse=True)
        country_markers = _build_country_markers(country_rows)
        wind_field = current.get("wind_field", {})
        wind_children = [
            dl.Polyline(
                positions=[
                    [lat, lon],
                    [lat + 0.35 * np.cos(np.radians(dir_)), lon + 0.35 * np.sin(np.radians(dir_))],
                ],
                color="#7dd3fc",
                weight=2,
                opacity=0.7,
            )
            for lat, lon, dir_ in zip(
                wind_field.get("lat", [])[:MAX_WIND_VECTORS],
                wind_field.get("lon", [])[:MAX_WIND_VECTORS],
                wind_field.get("dir", [])[:MAX_WIND_VECTORS],
            )
        ]
        paths = current.get("plume_paths", [])
        if not paths:
            return hazard_markers, event_children, country_markers, wind_children, []
        total = len(paths)
        fraction = (idx or 0) / max(len(current.get("time_frames", [])) - 1, 1)
        end = max(2, int(1 + fraction * total))
        positions = [[paths[0]["lat"], paths[0]["lon"]]] + [[p["lat"], p["lon"]] for p in paths[:end]]
        return hazard_markers, event_children, country_markers, wind_children, positions

    @app.callback(
        Output("main-map", "center"),
        Output("main-map", "zoom"),
        Input("country-filter", "value"),
        Input("country-select", "value"),
        Input("search-filter", "data"),
        State("country-bounds", "data"),
    )
    def update_map_focus(filter_vals, country_name, search_filter, bounds_data):
        if filter_vals and "on" in filter_vals and bounds_data and country_name in bounds_data:
            lon_min, lat_min, lon_max, lat_max = bounds_data[country_name]
            center = [(lat_min + lat_max) / 2, (lon_min + lon_max) / 2]
            return center, 4
        if search_filter and search_filter.get("lat") is not None:
            return [search_filter["lat"], search_filter["lon"]], 5
        return [10, 20], 2

    @app.callback(
        Output("global-map", "center"),
        Output("global-map", "zoom"),
        Input("search-filter", "data"),
    )
    def update_global_map_center(search_filter):
        if search_filter and search_filter.get("lat") is not None:
            return [search_filter["lat"], search_filter["lon"]], 4
        return dash.no_update, dash.no_update

    @app.callback(
        Output("country-summary", "children"),
        Input("country-select", "value"),
        State("live-data", "data"),
        State("country-bounds", "data"),
    )
    def update_country_summary(country_name, live_data, bounds_data):
        current = live_data or data
        hazard_index = np.array(current.get("hazard_index_layer", current.get("combined_hazard", [[0.0]])))
        pollutants = {
            "NO2": np.array(current.get("no2_layer", hazard_index)),
            "SO2": np.array(current.get("so2_layer", hazard_index)),
            "O3": np.array(current.get("o3_layer", hazard_index)),
            "Dust": np.array(current.get("dust_anomaly", hazard_index)),
            "Smoke": np.array(current.get("smoke_anomaly", hazard_index)),
        }
        fire_points = current.get("fire_points", [])
        summary = get_country_hazard_summary(country_name, hazard_index, pollutants, fire_points, bounds_data or {})
        return [
            html.Div(f"Country: {summary.get('country', country_name)}"),
            html.Div(f"Wildfires detected: {summary.get('wildfire_detections', 0)}"),
            html.Div(f"Dominant pollutant: {summary.get('dominant_pollutant', 'Unknown')}"),
            html.Div(f"Hazard score: {summary.get('hazard_score', 0)} ({summary.get('severity', 'Safe')})"),
        ]

    @app.callback(
        Output("country-risk-table", "children"),
        Input("live-data", "data"),
        State("country-bounds", "data"),
    )
    def update_country_table(live_data, bounds_data):
        current = live_data or data
        hazard_index = np.array(current.get("hazard_index_layer", current.get("combined_hazard", [[0.0]])))
        pollutants = {
            "NO2": np.array(current.get("no2_layer", hazard_index)),
            "SO2": np.array(current.get("so2_layer", hazard_index)),
            "O3": np.array(current.get("o3_layer", hazard_index)),
            "Dust": np.array(current.get("dust_anomaly", hazard_index)),
            "Smoke": np.array(current.get("smoke_anomaly", hazard_index)),
        }
        fire_points = current.get("fire_points", [])
        rows = []
        for name, bounds in (bounds_data or {}).items():
            summary = get_country_hazard_summary(name, hazard_index, pollutants, fire_points, bounds_data or {})
            summary["bounds"] = bounds
            rows.append(summary)
        rows.sort(key=lambda r: r.get("hazard_score", 0), reverse=True)
        return [
            html.Div(
                f"{i+1}. {r['country']} - {r['hazard_score']} ({r['severity']}) | Dominant: {r['dominant_pollutant']}",
                className="source-item",
            )
            for i, r in enumerate(rows[:20])
        ] or [html.Div("No country data")]

    @app.callback(
        Output("city-detail", "children"),
        Input("city-select", "value"),
        State("live-data", "data"),
        State("city-risk-extra", "data"),
    )
    def city_detail(city_name, live_data, extra_cities):
        current = live_data or data
        city = None
        for c in current.get("city_risks") or current.get("risk_table") or []:
            if c.get("city") == city_name:
                city = c
                break
        if not city:
            for c in extra_cities or []:
                if c.get("city") == city_name:
                    city = c
                    break
        if not city:
            return "No city selected."
        lat = city.get("lat")
        lon = city.get("lon")
        hazard_index = np.array(current.get("hazard_index_layer", current.get("combined_hazard", [[0.0]])))
        gas = np.array(current.get("no2_layer", hazard_index))
        so2 = np.array(current.get("so2_layer", hazard_index))
        o3 = np.array(current.get("o3_layer", hazard_index))
        dust = np.array(current.get("dust_anomaly", hazard_index))
        smoke = np.array(current.get("smoke_anomaly", hazard_index))
        if lat is not None and lon is not None:
            i, j = _nearest_cell(lat, lon, gas.shape)
            metrics = {
                "NO2": float(gas[i, j]),
                "SO2": float(so2[i, j]),
                "O3": float(o3[i, j]),
                "Dust": float(dust[i, j]),
                "Smoke": float(smoke[i, j]),
                "Hazard Index": float(hazard_index[i, j]),
            }
        else:
            metrics = {
                "NO2": city.get("no2", city.get("toxic_gas_risk", 0)),
                "Dust": city.get("dust_storm_risk", 0),
                "Smoke": city.get("industrial_emission_risk", 0),
                "Hazard Index": city.get("risk", 0),
            }
        return [
            html.Div(f"{city_name}"),
            html.Div(f"NO2: {metrics.get('NO2', 0):.2f}"),
            html.Div(f"SO2: {metrics.get('SO2', 0):.2f}"),
            html.Div(f"O3: {metrics.get('O3', 0):.2f}"),
            html.Div(f"Dust: {metrics.get('Dust', 0):.2f}"),
            html.Div(f"Smoke: {metrics.get('Smoke', 0):.2f}"),
            html.Div(f"Composite Hazard Index: {metrics.get('Hazard Index', 0):.2f}"),
        ]

    @app.callback(
        Output("city-select", "value"),
        Input({"type": "city-marker", "index": ALL}, "clickData"),
        State("city-select", "value"),
        prevent_initial_call=True,
    )
    def select_city_from_marker(_, current):
        ctx = dash.callback_context
        if not ctx.triggered:
            return current
        triggered = ctx.triggered[0]["prop_id"].split(".")[0]
        if not triggered:
            return current
        try:
            trigger_id = json.loads(triggered)
        except json.JSONDecodeError:
            return current
        if trigger_id.get("type") == "city-marker":
            return trigger_id.get("index", current)
        return current

    @app.callback(
        Output("intel-data", "data"),
        Output("intel-status", "children"),
        Input("intel-search-btn", "n_clicks"),
        State("intel-query", "value"),
        State("live-data", "data"),
        prevent_initial_call=True,
    )
    def run_intel_search(_, query, live_data):
        if not query:
            return dash.no_update, [html.Div("Enter a city name to analyze.")]
        current = live_data or data
        intel = build_city_intel(query, current, use_model=True)
        if intel.get("error"):
            return {}, [html.Div(intel["error"])]
        status_info = load_training_status(Path("data/demo"))
        intel["model_status"] = status_info
        report_path = save_city_report(intel, Path("reports"))
        intel["report_path"] = str(report_path)
        status = [
            html.Div(f"Location: {intel.get('name', query)}"),
            html.Div(f"Country: {intel.get('country', '--')}"),
            html.Div(f"Coordinates: {intel.get('lat', 0):.3f}, {intel.get('lon', 0):.3f}"),
            html.Div(f"Updated: {intel.get('timestamp', '--')}"),
            html.Div(f"Report Saved: {intel.get('report_path', '--')}"),
        ]
        return intel, status

    @app.callback(
        Output("intel-map", "center"),
        Output("intel-map", "zoom"),
        Output("intel-marker-layer", "children"),
        Output("intel-weather", "children"),
        Output("intel-chemistry", "children"),
        Output("intel-forecast", "children"),
        Output("intel-health", "children"),
        Output("intel-rain", "children"),
        Output("intel-wildfire", "children"),
        Output("intel-model-status", "children"),
        Input("intel-data", "data"),
    )
    def update_intel_view(intel):
        if not intel:
            empty = [html.Div("Run a city intel search to populate this panel.")]
            return dash.no_update, dash.no_update, [], empty, empty, empty, empty, empty, empty, empty
        lat = intel.get("lat")
        lon = intel.get("lon")
        if lat is None or lon is None:
            empty = [html.Div("Location not resolved.")]
            return dash.no_update, dash.no_update, [], empty, empty, empty, empty, empty, empty, empty

        marker = [
            dl.Marker(
                position=[lat, lon],
                children=dl.Tooltip(f"{intel.get('name', 'City')}"),
            )
        ]

        weather = intel.get("weather") or {}
        weather_rows = [
            html.Div(f"Temperature: {weather.get('temperature', '--')} C"),
            html.Div(f"Wind Speed: {weather.get('wind_speed', '--')} km/h"),
            html.Div(f"Wind Direction: {weather.get('wind_direction', '--')} deg"),
            html.Div(f"Precip Now: {weather.get('precip_now', '--')} mm"),
            html.Div(f"Avg Wind (24h): {weather.get('avg_wind_24h', '--')} km/h"),
        ]

        air = intel.get("air") or {}
        air_values = air.get("values") or {}
        chem = intel.get("chemicals") or {}
        if air_values:
            chem_rows = [
                html.Div(f"NO2: {air_values.get('no2', '--')}"),
                html.Div(f"SO2: {air_values.get('so2', '--')}"),
                html.Div(f"O3: {air_values.get('o3', '--')}"),
                html.Div(f"PM2.5: {air_values.get('pm25', '--')}"),
                html.Div(f"PM10: {air_values.get('pm10', '--')}"),
                html.Div(f"Source: {air.get('source', 'OpenAQ')}"),
            ]
        else:
            chem_rows = [
                html.Div(f"NO2 (model): {chem.get('no2', '--'):.3f}" if chem.get("no2") is not None else "NO2 (model): --"),
                html.Div(f"SO2 (model): {chem.get('so2', '--'):.3f}" if chem.get("so2") is not None else "SO2 (model): --"),
                html.Div(f"O3 (model): {chem.get('o3', '--'):.3f}" if chem.get("o3") is not None else "O3 (model): --"),
                html.Div("Source: AERIS hazard layers"),
            ]

        forecast = intel.get("forecast") or {}
        hazard_score = intel.get("hazard_score", 0)
        hazard_level = intel.get("hazard_level", "--")
        forecast_rows = [
            html.Div(f"Current Risk: {hazard_score:.1f} ({hazard_level})"),
            html.Div(f"24h Forecast: {forecast.get('risk_24h', '--')}"),
            html.Div(f"48h Forecast: {forecast.get('risk_48h', '--')}"),
            html.Div(f"72h Forecast: {forecast.get('risk_72h', '--')}"),
            html.Div(f"Forecast Source: {intel.get('forecast_source', '--')}"),
        ]

        health_note = intel.get("health_note", "No guidance available.")
        controls = intel.get("controls") or []
        impacts = intel.get("health_impacts") or []
        groups = intel.get("health_groups") or []
        disclaimer = intel.get("health_disclaimer", "Informational only.")
        health_rows = (
            [html.Div(health_note)]
            + [html.Div(item) for item in impacts[:3]]
            + [html.Div(item) for item in controls[:3]]
            + ([html.Div("Sensitive Groups:")] if groups else [])
            + [html.Div(item) for item in groups[:3]]
            + [html.Div(disclaimer)]
        )

        rain_prob = weather.get("rain_probability_max")
        rain_rows = [
            html.Div(f"Rain Chance (24h max): {rain_prob if rain_prob is not None else '--'}%"),
            html.Div(f"Rain Hours (24h): {weather.get('rain_hours', '--')}"),
            html.Div(f"Expected Rain (24h): {weather.get('rain_mm', '--')} mm"),
            html.Div(f"Estimated Washout: {forecast.get('washout_percent', '--')}%"),
        ]

        wildfire = intel.get("wildfire_risk") or {}
        wildfire_rows = [
            html.Div(f"Risk: {wildfire.get('risk_score', '--')} ({wildfire.get('risk_level', '--')})"),
            html.Div(
                f"Drivers: {', '.join(wildfire.get('drivers', [])) if wildfire.get('drivers') else '--'}"
            ),
        ]

        model_status = intel.get("model_status") or {}
        status_label = "Training" if model_status.get("last_train", "--") == "--" else "Trained"
        model_rows = [
            html.Div(f"Status: {status_label}"),
            html.Div(f"Last Trained: {model_status.get('last_train', '--')}"),
            html.Div(f"Samples: {model_status.get('samples', '--')}"),
            html.Div(f"Features: {len(model_status.get('features', []))}"),
        ]

        return (
            [lat, lon],
            7,
            marker,
            weather_rows,
            chem_rows,
            forecast_rows,
            health_rows,
            rain_rows,
            wildfire_rows,
            model_rows,
        )

    @app.callback(
        Output("report-download", "data"),
        Input("download-report", "n_clicks"),
        prevent_initial_call=True,
    )
    def download_report(_):
        report_path = Path("reports/environmental_report.pdf")
        if report_path.exists():
            return dcc.send_file(str(report_path))
        return dcc.send_string("Report not found", "environmental_report.txt")

    app.run(host="0.0.0.0", port=port, debug=False)


__all__ = ["run_dashboard"]
