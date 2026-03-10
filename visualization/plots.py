"""
Plotly figure builders for the Scientific Visualization Panel.
"""
from __future__ import annotations

import numpy as np
import plotly.express as px
import plotly.graph_objects as go


def heatmap(title: str, grid: np.ndarray) -> go.Figure:
    fig = px.imshow(
        grid,
        color_continuous_scale="Turbo",
        origin="lower",
        aspect="auto",
    )
    fig.update_layout(
        title=title,
        margin=dict(l=10, r=10, t=40, b=10),
        coloraxis_colorbar=dict(title="Risk"),
        template="plotly_dark",
    )
    return fig


def trend_lines(series: dict) -> go.Figure:
    fig = go.Figure()
    for name, values in series.items():
        fig.add_trace(go.Scatter(y=values, mode="lines", name=name))
    fig.update_layout(
        template="plotly_dark",
        title="Atmospheric Trends",
        xaxis_title="Time (arbitrary)",
        yaxis_title="Index",
        margin=dict(l=10, r=10, t=40, b=10),
    )
    return fig


def forecast_plot(forecast: dict) -> go.Figure:
    steps = forecast.get("steps", [])
    values = forecast.get("forecast", [])
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=steps, y=values, mode="lines+markers", name="Forecast"))
    fig.update_layout(
        title="Hazard Forecast (24-72h)",
        template="plotly_dark",
        xaxis_title="Hours ahead",
        yaxis_title="Risk (0-1)",
        margin=dict(l=10, r=10, t=40, b=10),
    )
    return fig


def timeline_plot(timeline: list) -> go.Figure:
    if not timeline:
        return go.Figure()
    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            x=[e["timestamp"] for e in timeline],
            y=[e["risk"] for e in timeline],
            text=[e["hazard"] for e in timeline],
            marker_color="#ff8c69",
        )
    )
    fig.update_layout(
        title="Global Event Timeline",
        template="plotly_dark",
        xaxis_title="Time",
        yaxis_title="Risk",
        margin=dict(l=10, r=10, t=40, b=10),
    )
    return fig


def plume_trajectory_plot(traj: dict) -> go.Figure:
    if not traj or "trajectory" not in traj:
        return go.Figure()
    lats = [p["lat"] for p in traj["trajectory"]]
    lons = [p["lon"] for p in traj["trajectory"]]
    fig = go.Figure()
    fig.add_trace(
        go.Scattergeo(
            lon=lons,
            lat=lats,
            mode="lines+markers",
            marker=dict(color="#ff6b6b", size=6, symbol="arrow-up"),
            line=dict(color="#5dd5ff", width=2, dash="solid"),
            name="Plume path",
        )
    )
    # add arrow annotation roughly mid-path
    if len(lats) >= 2:
        mid = len(lats) // 2
        fig.add_annotation(
            x=lons[mid],
            y=lats[mid],
            xref="x",
            yref="y",
            text="→",
            showarrow=False,
            font=dict(size=16, color="#ff6b6b"),
        )
    fig.update_layout(
        title=f"Plume Trajectory (heading {traj.get('heading_deg','--')}°)",
        geo=dict(projection_type="natural earth"),
        margin=dict(l=10, r=10, t=40, b=10),
        template="plotly_dark",
    )
    return fig


__all__ = ["heatmap", "trend_lines", "forecast_plot", "timeline_plot", "plume_trajectory_plot"]
