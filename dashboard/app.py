"""
Dash dashboard for AERIS – Atmospheric Environmental Risk Intelligence System.
Styled with glassmorphism and dark theme; uses Leaflet map layers and Plotly panels.
"""
from __future__ import annotations

from pathlib import Path
from typing import Dict, List

import dash
from dash import Dash, dcc, html
from dash.dependencies import Input, Output
import dash_leaflet as dl
import numpy as np

from visualization.plots import (
    heatmap,
    trend_lines,
    forecast_plot,
    timeline_plot,
    plume_trajectory_plot,
)


def _grid_to_heatmap_points(grid: np.ndarray, lat0=-50, lat1=70, lon0=-130, lon1=140):
    h, w = grid.shape
    lats = np.linspace(lat0, lat1, h)
    lons = np.linspace(lon0, lon1, w)
    points = []
    for i, lat in enumerate(lats):
        for j, lon in enumerate(lons):
            val = float(grid[i, j])
            if val < 0.05:
                continue
            points.append([lat, lon, val])
    return points


def _alert_items(alerts: List[Dict]):
    if not alerts:
        return html.Div("No active alerts", className="alert empty")
    return [
        html.Div(
            [
                html.Div(alert["title"], className="alert-title"),
                html.Div(f"Severity: {alert.get('severity', '--')}", className="alert-severity"),
                html.Div(alert.get("summary") or alert.get("time", ""), className="alert-summary"),
            ],
            className="alert",
        )
        for alert in alerts
    ]


def build_layout(data: Dict) -> html.Div:
    combined = np.array(data["combined_hazard"])
    gas = np.array(data["no2_layer"])
    so2 = np.array(data.get("so2_layer", data["no2_layer"]))
    o3 = np.array(data.get("o3_layer", data["no2_layer"]))
    smoke = np.array(data["smoke_anomaly"])
    dust = np.array(data["dust_anomaly"])
    recon = np.array(data["recon_anomaly"])
    anomaly_prob = np.array(data.get("anomaly_probability", combined))
    global_index = data.get("global_risk_index", round(float(combined.mean() * 100), 1))
    fused = np.array(data.get("fused_layer", combined))
    hazard_index_layer = np.array(data.get("hazard_index_layer", combined * 100))
    swath_points = data.get("swath_points", [])
    time_frames = data.get("time_frames", [])
    source_label = data.get("source_label", "")
    source_conf = data.get("source_confidence", "")
    exposure = data.get("exposure", {})
    plume_paths = data.get("plume_paths", [])
    wind_field = data.get("wind_field", {})
    hazard_forecasts = data.get("hazard_forecasts", {})
    city_list = data.get("city_risks") or data.get("risk_table") or []
    mode_text = "Satellite Data" if (list(Path("data/demo").glob("*.nc")) or list(Path("data/demo").glob("*.tif"))) else "Simulation"
    source_ranked = data.get("source_ranked", [])
    orbits = data.get("orbits", {})

    def layer_markers(grid: np.ndarray, color: str) -> List:
        pts = _grid_to_heatmap_points(grid)
        top_pts = sorted(pts, key=lambda p: p[2], reverse=True)[:500]
        return [
            dl.CircleMarker(
                center=[lat, lon],
                radius=5 + 8 * val,
                color=color,
                weight=1,
                fill=True,
                fillColor=color,
                fillOpacity=0.25 + 0.5 * val,
            )
            for lat, lon, val in top_pts
        ]

    gas_layer = dl.LayerGroup(layer_markers(gas, "#ff6b6b"))
    so2_layer = dl.LayerGroup(layer_markers(so2, "#ffb347"))
    o3_layer = dl.LayerGroup(layer_markers(o3, "#66d9ef"))
    smoke_layer = dl.LayerGroup(layer_markers(smoke, "#ffaa33"))
    dust_layer = dl.LayerGroup(layer_markers(dust, "#8c7bff"))
    hazard_layer = dl.LayerGroup(layer_markers(hazard_index_layer / 100, "#00e676"))
    swath_layer = dl.LayerGroup(
        [
            dl.CircleMarker(
                center=[p["lat"], p["lon"]],
                radius=4,
                color="#ffffff",
                fill=True,
                fillColor="#ffef5a",
                fillOpacity=0.6,
            )
            for p in swath_points[:800]
        ]
    )
    wind_layer = dl.LayerGroup(
        [
            dl.Polyline(
                positions=[
                    [lat, lon],
                    [lat + 0.4 * np.cos(np.radians(dir_)), lon + 0.4 * np.sin(np.radians(dir_))],
                ],
                color="#8cf0ff",
                weight=2,
                opacity=0.7,
            )
            for lat, lon, dir_ in zip(
                wind_field.get("lat", [])[:400],
                wind_field.get("lon", [])[:400],
                wind_field.get("dir", [])[:400],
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
    plume_layer = dl.LayerGroup(
        [
            dl.Polyline(
                positions=[[data.get("plume", {}).get("trajectory", [{}])[0].get("lat", 0), data.get("plume", {}).get("trajectory", [{}])[0].get("lon", 0)]]
            )
        ]
    )
    if plume_paths:
        plume_layer = dl.LayerGroup(
            [
                dl.Polyline(
                    positions=[[plume_paths[0]["lat"], plume_paths[0]["lon"]]] + [[p["lat"], p["lon"]] for p in plume_paths],
                    color="#ff6b6b",
                    weight=2,
                    opacity=0.6,
                )
            ]
        )

    cards = [
        ("Global Risk Index", f"{global_index:.1f} / 100"),
        ("Max NO₂", f"{gas.max():.2f}"),
        ("Max SO₂", f"{so2.max():.2f}"),
        ("Max O₃", f"{o3.max():.2f}"),
    ]

    city_source = data.get("city_risks") or data.get("risk_table", [])
    city_rows = []
    for item in city_source:
        if "risk" in item:
            city_rows.append(
                html.Div(
                    [
                        html.Div(item["city"], className="city-name"),
                        html.Div(f"Composite Risk: {item['risk']}", className="city-metric"),
                    ],
                    className="city-row",
                )
            )
        else:
            city_rows.append(
                html.Div(
                    [
                        html.Div(item["city"], className="city-name"),
                        html.Div(f"Toxic Gas: {item['toxic_gas_risk']}", className="city-metric"),
                        html.Div(f"Dust: {item['dust_storm_risk']}", className="city-metric"),
                        html.Div(
                            f"Industrial: {item['industrial_emission_risk']}",
                            className="city-metric",
                        ),
                    ],
                    className="city-row",
                )
            )

    hazard_heatmap = dcc.Graph(
        figure=heatmap("Combined Hazard Heatmap", combined), className="graph-card"
    )
    time_slider = dcc.Slider(
        id="time-slider",
        min=0,
        max=max(len(time_frames) - 1, 0),
        step=1,
        value=max(len(time_frames) // 2, 0),
        marks={i: f["label"] for i, f in enumerate(time_frames)} if time_frames else None,
        tooltip={"placement": "bottom", "always_visible": False},
    )
    time_heatmap = dcc.Graph(id="time-heatmap", className="graph-card", figure=heatmap("Temporal View", combined))
    play_button = html.Button("Play", id="time-play", n_clicks=0, className="play-btn")
    play_state = dcc.Store(id="time-play-state", data=False)
    play_interval = dcc.Interval(id="time-interval", interval=1500, n_intervals=0, disabled=True)
    fused_panel = dcc.Graph(figure=heatmap("Unified Atmospheric Analysis", fused), className="graph-card")
    tox_panel = dcc.Graph(figure=heatmap("Atmospheric Toxicity (NO₂/SO₂)", gas), className="graph-card")
    anomaly_panel = dcc.Graph(figure=heatmap("Pollution Anomaly Map", anomaly_prob), className="graph-card")
    smoke_panel = dcc.Graph(figure=heatmap("Wildfire Smoke Spread", smoke), className="graph-card")
    dust_panel = dcc.Graph(figure=heatmap("Dust Storm Tracking", dust), className="graph-card")
    aerosol_panel = dcc.Graph(
        figure=heatmap("Aerosol Anomaly", recon), className="graph-card"
    )
    twin_panel = dcc.Graph(figure=heatmap("Digital Twin Forecast (24h)", np.array(data.get("twin_forecast", combined))), className="graph-card")
    plume_fig = dcc.Graph(figure=plume_trajectory_plot(data.get("plume", {})), className="graph-card")
    hazard_index_fig = dcc.Graph(figure=heatmap("Combined Hazard Index", hazard_index_layer / 100), className="graph-card")
    trends = dcc.Graph(
        figure=trend_lines(
            {
                "Toxic Gas": np.linspace(0.3, 0.7, 40) + 0.05 * np.sin(np.linspace(0, 6, 40)),
                "Dust Storm": np.linspace(0.2, 0.6, 40),
                "Smoke": np.linspace(0.25, 0.55, 40),
            }
        ),
        className="graph-card",
    )
    forecast_fig = dcc.Graph(figure=forecast_plot(data.get("forecast", {})), className="graph-card")
    timeline_fig = dcc.Graph(figure=timeline_plot(data.get("timeline", [])), className="graph-card")
    risk_trend_fig = dcc.Graph(
        figure=trend_lines({"Global Risk": data.get("risk_trend", [])}), className="graph-card"
    )
    exposure_panel = html.Div(
        className="glass cities-panel",
        children=[
            html.Div("Population Exposure Model", className="panel-title"),
            html.Div(
                [
                    html.Div(f"Estimated exposed: {exposure.get('estimated_population','--'):,}"),
                    html.Div(f"High exposure: {exposure.get('high_exposure_population','--'):,}"),
                ],
                className="analysis-meta",
            ),
        ],
    )

    return html.Div(
        className="page",
        children=[
            html.Div(
                className="hero",
                children=[
                    html.Div("AERIS", className="brand"),
                    html.Div(
                        "Atmospheric Environmental Risk Intelligence System",
                        className="subtitle",
                    ),
                    html.Div(
                        "Research-grade atmospheric hazard intelligence with satellite-informed AI.",
                        className="tagline",
                    ),
                ],
            ),
            html.Div(
                className="top-grid",
                children=[
                    html.Div(
                        className="map-panel glass",
                        children=[
                            html.Div("Global Hazard Map", className="panel-title"),
                            dl.Map(
                                id="main-map",
                                center=[10, 20],
                                zoom=2,
                                children=[
                                    dl.LayersControl(
                                        [
                                            dl.BaseLayer(dl.TileLayer(url="https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png"), name="OSM", checked=True),
                                            dl.Overlay(gas_layer, name="NO2 concentration", checked=True),
                                            dl.Overlay(so2_layer, name="SO2 concentration", checked=False),
                                            dl.Overlay(o3_layer, name="O3 concentration", checked=False),
                                            dl.Overlay(smoke_layer, name="Smoke layer", checked=True),
                                            dl.Overlay(dust_layer, name="Dust layer", checked=False),
                                            dl.Overlay(hazard_layer, name="Combined Hazard Index", checked=False),
                                            dl.Overlay(swath_layer, name="Satellite Swath", checked=True),
                                            dl.Overlay(wind_layer, name="Wind Vectors", checked=False),
                                            dl.Overlay(orbit_layer, name="Satellite Orbits", checked=False),
                                            dl.Overlay(plume_layer, name="Plume Trajectory", checked=True),
                                        ],
                                        position="topright",
                                    )
                                ],
                                style={"height": "460px", "width": "100%", "borderRadius": "18px"},
                            ),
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
                                    html.Div(f"{i+1}. {r['lat']:.1f}°, {r['lon']:.1f}° – Risk {r['risk']:.2f}")
                                    for i, r in enumerate(data.get("top_regions", [])[:5])
                                ]
                                or [html.Div("No regions computed")],
                                className="list",
                            ),
                            html.Div("Active Events", className="panel-subtitle"),
                            html.Div(
                                [html.Div(f"• {e['hazard']} at {e['location']} (risk {e['risk']})") for e in data.get("timeline", [])[:3]]
                                or [html.Div("No active events")],
                                className="list",
                            ),
                            html.Div("Satellite Sources", className="panel-subtitle", style={"marginTop": "10px"}),
                            html.Div(
                                [
                                    html.Div("Sentinel-5P (NO₂ / SO₂)", className="source-item"),
                                    html.Div("MODIS Smoke Detection", className="source-item"),
                                    html.Div("NOAA Dust Monitoring", className="source-item"),
                                    html.Div("Update Cycle: 6 hours • Confidence Score: 0.78", className="source-meta"),
                                ],
                                className="list",
                            ),
                            html.Div("Hazard Formula", className="panel-subtitle", style={"marginTop": "10px"}),
                            html.Div(data.get("hazard_formula", ""), className="list"),
                            html.Div("Local View", className="panel-subtitle", style={"marginTop": "10px"}),
                            html.Div(id="local-breakdown", className="list"),
                            html.Div("Mode Indicator", className="panel-subtitle", style={"marginTop": "10px"}),
                            html.Div(f"Mode: {mode_text}", className="list"),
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
                            html.Div("Hazard Alerts", className="panel-title"),
                            html.Div(_alert_items(data["alerts"]), className="alerts-list"),
                        ],
                    ),
                    html.Div(
                        className="glass cities-panel",
                        children=[
                            html.Div("City Risk Scores", className="panel-title"),
                            html.Div(city_rows, className="city-table"),
                        ],
                    ),
                    html.Div(
                        className="glass cities-panel",
                        children=[
                            html.Div("AI Hazard Analysis", className="panel-title"),
                            html.Div(data.get("explanation", "No events detected"), className="analysis-text"),
                            html.Div(
                                [
                                    html.Div(f"Origin: {data.get('plume', {}).get('origin','Industrial Zone')}"),
                                    html.Div(f"Direction: {data.get('plume', {}).get('heading_deg','--')}°"),
                                    html.Div(f"Spread Speed: {data.get('plume', {}).get('speed_kmh','--')} km/h (est.)"),
                                    html.Div(f"Probable Source: {source_label} (confidence {source_conf})"),
                                ],
                                className="analysis-meta",
                            ),
                        ],
                    ),
                ],
            ),
            html.Div(
                className="glass cascades-panel",
                children=[
                    html.Div("Hazard Cascade Analysis", className="panel-title"),
                    html.Div(
                        [
                            html.Div(
                                [
                                    html.Span(c["chain"], className="cascade-chain"),
                                    html.Span(f" Likelihood: {c['likelihood']}", className="cascade-lik"),
                                    html.Div(c["note"], className="cascade-note"),
                                ],
                                className="cascade-item",
                            )
                            for c in data.get("cascades", [])
                        ]
                        or [html.Div("No cascade detected")],
                        className="list",
                    ),
                ],
                style={"margin": "12px 0", "padding": "14px"},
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
                    time_slider,
                    time_heatmap,
                    risk_trend_fig,
                    trends,
                ],
            ),
            exposure_panel,
        ],
    )

    exposure_panel = html.Div(
        className="glass cities-panel",
        children=[
            html.Div("Population Exposure Model", className="panel-title"),
            html.Div(
                [
                    html.Div(f"Estimated exposed: {exposure.get('estimated_population','--'):,}"),
                    html.Div(f"High exposure: {exposure.get('high_exposure_population','--'):,}"),
                ],
                className="analysis-meta",
            ),
        ],
    )

    return html.Div(
        className="page",
        children=[
            html.Div(f"Mode: {mode_text}", className="source-meta", style={"marginBottom": "6px"}),
            html.Div(
                className="hero",
                children=[
                    html.Div("AERIS", className="brand"),
                    html.Div(
                        "Atmospheric Environmental Risk Intelligence System",
                        className="subtitle",
                    ),
                    html.Div(
                        "Research-grade atmospheric hazard intelligence with satellite-informed AI.",
                        className="tagline",
                    ),
                ],
            ),
            html.Div(
                className="top-grid",
                children=[
                    html.Div(
                        className="map-panel glass",
                        children=[
                            html.Div("Global Hazard Map", className="panel-title"),
                            dl.Map(
                                id="main-map",
                                center=[10, 20],
                                zoom=2,
                                children=[
                                    dl.LayersControl(
                                        [
                                            dl.BaseLayer(dl.TileLayer(url="https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png"), name="OSM", checked=True),
                                            dl.Overlay(gas_layer, name="NO2 concentration", checked=True),
                                            dl.Overlay(so2_layer, name="SO2 concentration", checked=False),
                                            dl.Overlay(o3_layer, name="O3 concentration", checked=False),
                                            dl.Overlay(smoke_layer, name="Smoke layer", checked=True),
                                            dl.Overlay(dust_layer, name="Dust layer", checked=False),
                                            dl.Overlay(hazard_layer, name="Combined Hazard Index", checked=False),
                                            dl.Overlay(swath_layer, name="Satellite Swath", checked=True),
                                        ],
                                        position="topright",
                                    )
                                ],
                                style={"height": "460px", "width": "100%", "borderRadius": "18px"},
                            ),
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
                                    html.Div(f"{i+1}. {r['lat']:.1f}°, {r['lon']:.1f}° – Risk {r['risk']:.2f}")
                                    for i, r in enumerate(data.get("top_regions", [])[:5])
                                ]
                                or [html.Div("No regions computed")],
                                className="list",
                            ),
                            html.Div("Active Events", className="panel-subtitle"),
                            html.Div(
                                [html.Div(f"• {e['hazard']} at {e['location']} (risk {e['risk']})") for e in data.get("timeline", [])[:3]]
                                or [html.Div("No active events")],
                                className="list",
                            ),
                            html.Div("Satellite Sources", className="panel-subtitle", style={"marginTop": "10px"}),
                            html.Div(
                                [
                                    html.Div("Sentinel-5P (NO₂ / SO₂)", className="source-item"),
                                    html.Div("MODIS Smoke Detection", className="source-item"),
                                    html.Div("NOAA Dust Monitoring", className="source-item"),
                                    html.Div("Update Cycle: 6 hours • Confidence Score: 0.78", className="source-meta"),
                                ],
                                className="list",
                            ),
                            html.Div("Hazard Formula", className="panel-subtitle", style={"marginTop": "10px"}),
                            html.Div(data.get("hazard_formula", ""), className="list"),
                            html.Div("Local View", className="panel-subtitle", style={"marginTop": "10px"}),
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
                            html.Div("Hazard Alerts", className="panel-title"),
                            html.Div(_alert_items(data["alerts"]), className="alerts-list"),
                        ],
                    ),
                    html.Div(
                        className="glass cities-panel",
                        children=[
                            html.Div("AI Hazard Analysis", className="panel-title"),
                            html.Div(data.get("explanation", "No events detected"), className="analysis-text"),
                            html.Div(
                                [
                                    html.Div(f"Origin: {data.get('plume', {}).get('origin','Industrial Zone')}"),
                                    html.Div(f"Direction: {data.get('plume', {}).get('heading_deg','--')}°"),
                                    html.Div(f"Spread Speed: {data.get('plume', {}).get('speed_kmh','--')} km/h (est.)"),
                                    html.Div(f"Probable Source: {source_label} (confidence {source_conf})"),
                                    html.Div(f"Prediction Confidence: {source_conf}"),
                                ],
                                className="analysis-meta",
                            ),
                            html.Div("Source Probabilities", className="panel-subtitle", style={"marginTop": "8px"}),
                            html.Div(
                                [
                                    html.Div(
                                        [
                                            html.Span(name, className="source-item"),
                                            html.Div(
                                                style={
                                                    "width": f"{prob*100}%",
                                                    "height": "6px",
                                                    "background": "#5dd5ff",
                                                    "borderRadius": "6px",
                                                    "boxShadow": "0 0 6px rgba(93,213,255,0.6)",
                                                }
                                            ),
                                            html.Span(f"{prob:.2f}", className="source-meta"),
                                        ],
                                        className="list",
                                    )
                                    for name, prob in source_ranked[:4]
                                ]
                                or [html.Div("No ranking available", className="source-meta")],
                            ),
                        ],
                    ),
                    html.Div(
                        className="glass cities-panel",
                        children=[
                            html.Div("City Risk Detail", className="panel-title"),
                            dcc.Dropdown(
                                id="city-select",
                                options=[{"label": c.get("city", f"City{i}"), "value": c.get("city", f"City{i}")} for i, c in enumerate(city_list)],
                                value=city_list[0]["city"] if city_list else None,
                                clearable=False,
                            ),
                            html.Div(id="city-detail", className="analysis-meta"),
                        ],
                    ),
                ],
            ),
            exposure_panel,
            html.Div(
                className="glass cascades-panel",
                children=[
                    html.Div("Hazard Cascade Analysis", className="panel-title"),
                    html.Div(
                        [
                            html.Div(
                                [
                                    html.Span(c["chain"], className="cascade-chain"),
                                    html.Span(f" Likelihood: {c['likelihood']}", className="cascade-lik"),
                                    html.Div(c["note"], className="cascade-note"),
                                ],
                                className="cascade-item",
                            )
                            for c in data.get("cascades", [])
                        ]
                        or [html.Div("No cascade detected")],
                        className="list",
                    ),
                ],
                style={"margin": "12px 0", "padding": "14px"},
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
                    time_slider,
                    play_button,
                    play_interval,
                    play_state,
                    time_heatmap,
                    risk_trend_fig,
                    trends,
                ],
            ),
            html.Div(
                "Click a city row to open detailed atmospheric risk (NO₂, SO₂, O₃, Composite, Exposure).",
                className="source-meta",
                style={"marginTop": "8px"},
            ),
        ],
    )


def run_dashboard(data: Dict, port: int = 8050) -> None:
    app: Dash = dash.Dash(
        __name__,
        title="AERIS – Atmospheric Environmental Risk Intelligence",
        suppress_callback_exceptions=True,
        assets_folder=str(Path(__file__).parent / "assets"),
    )
    app.layout = build_layout(data)

    @app.callback(
        Output("time-heatmap", "figure"),
        Input("time-slider", "value"),
    )
    def update_time_heatmap(idx):
        frames = data.get("time_frames", [])
        if not frames:
            return heatmap("Temporal View", np.array(data["combined_hazard"]))
        idx = int(idx or 0)
        frame = frames[min(max(idx, 0), len(frames) - 1)]
        grid = np.array(frame["grid"])
        return heatmap(f"Temporal View {frame['label']}", grid)

    @app.callback(
        Output("local-breakdown", "children"),
        Input("main-map", "zoom"),
    )
    def local_breakdown(zoom):
        if zoom is None or zoom < 8:
            return "Zoom in to see city-level pollutant breakdown."
        city = (data.get("city_risks") or data.get("risk_table") or [{}])[0]
        if not city:
            return "No city data."
        # show pollutant breakdown if available
        if "risk" in city:
            return f"{city.get('city','City')}: Composite Risk {city['risk']}"
        return f"{city.get('city','City')}: NO₂ {city.get('toxic_gas_risk','--')} | Dust {city.get('dust_storm_risk','--')} | Industrial {city.get('industrial_emission_risk','--')}"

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
    )
    def advance_time(n, play, current):
        frames = data.get("time_frames", [])
        if not play or not frames:
            return current
        next_val = ((current or 0) + 1) % len(frames)
        return next_val

    @app.callback(
        Output("city-detail", "children"),
        Input("city-select", "value"),
    )
    def city_detail(city_name):
        city = None
        for c in data.get("city_risks") or data.get("risk_table") or []:
            if c.get("city") == city_name:
                city = c
                break
        if not city:
            return "No city selected."
        return f"{city_name}: Risk {city.get('risk', city.get('toxic_gas_risk','--'))}"

    app.run(host="0.0.0.0", port=port, debug=False)


__all__ = ["run_dashboard"]
