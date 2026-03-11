"""
Demo pipeline for AERIS:
- Loads (or synthesizes) satellite-like rasters
- Runs detection and prediction models
- Produces risk maps, alerts, and summary stats for the dashboard
"""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Dict, List

import numpy as np
from sklearn.ensemble import IsolationForest

from scripts.fetch_samples import download_or_fallback
from ai.alerts import generate_alerts, log_alerts
from ai.anomaly_detection import detect_anomalies
from ai.cascade import detect_cascades
from ai.data_ingestion import DataIngestionConfig, DataIngestionPipeline
from ai.digital_twin import AtmosphereTwin, TwinConfig
from ai.fusion import FusionConfig, FusionEngine
from ai.forecast import ForecastEngine
from aeris.data.satellite_swath_loader import swath_to_grid
from aeris.analysis.spatial_smoothing import smooth
from aeris.analysis.interpolation import interpolate, save_interpolation
from aeris.analysis.hazard_formula import hazard_score, hazard_level, FORMULA_TEXT
from aeris.analysis.city_risk_model import compute_city_risk
from aeris.forecast.pollution_forecast import forecast_all
from aeris.environment.wind_field import generate_wind_field
from aeris.simulation.gaussian_plume import gaussian_plume
from aeris.simulation.plume_advection import advect_pollution
from ai.hazard_index import compute_hazard_index, save_hazard_layer
from ai.pollution_forecast import predict_no2
from ai.alert_engine import build_alerts
from ai.explainer import explain_event
from ai.models import (
    AutoencoderAnomaly,
    GasAnomalyDetector,
    RiskPredictor,
    TorchModelWrapper,
    build_device,
)
from ai.risk_index import global_risk_index, top_hazard_regions, WORLD_BOUNDS
from ai.synth_data import generate_demo_rasters
from ai.plume_tracking import track_plume
from report_generator import generate_report
from aeris.analysis.global_hotspots import top_hotspots
from aeris.analysis.emission_sources import detect_sources
from aeris.alerts.notifier import send_email, send_sms, send_webhook
from aeris.simulation.hysplit_like import forward_trajectory
from aeris.analysis.source_attribution import attribute_source
from aeris.analysis.population_exposure import estimate_exposure
from aeris.simulation.plume_paths import multi_horizon_paths
from data_pipeline.satellite_loader import load_sentinel_gas, load_modis_aerosol, load_noaa_dust
from analysis.temporal_change_detector import detect_change
from ai.source_classifier import classify_source
from analysis.population_exposure import load_population, population_exposure
from forecast.digital_twin_forecast import forecast_digital_twin
from models.source_classifier import classify_source
from forecast_engine import forecast_horizons
from aeris.analysis.population_exposure import load_population_density
from aeris.environment.wind_field import generate_wind_field
from core.data_pipeline import fetch_live_snapshot
from alerts.alert_engine import generate_environmental_alerts


class DemoPipeline:
    def __init__(self, data_dir: Path, live_only: bool = False) -> None:
        self.data_dir = data_dir
        self.live_only = live_only
        self.device = build_device()
        self.gas_detector = TorchModelWrapper(GasAnomalyDetector(), self.device)
        self.autoencoder = TorchModelWrapper(AutoencoderAnomaly(), self.device)
        self.risk_predictor = RiskPredictor()
        self.iso_forest = IsolationForest(contamination=0.05, random_state=42)
        self.forecast_engine = ForecastEngine(self.device)
        self.ingestor = DataIngestionPipeline(DataIngestionConfig(data_dir=data_dir))
        self.fusion_engine = FusionEngine(FusionConfig())

    def run(self) -> Dict:
        # Attempt to pull small sample rasters; fallback to synthetic if offline.
        download_or_fallback(self.data_dir)
        layers = self.ingestor.load()
        grids = generate_demo_rasters(self.data_dir)  # fallback meta
        grid_meta = grids["meta"]

        # Try real data overrides
        real_no2 = load_sentinel_gas(self.data_dir, "no2")
        real_so2 = load_sentinel_gas(self.data_dir, "so2")
        real_aod = load_modis_aerosol(self.data_dir)
        real_dust = load_noaa_dust(self.data_dir)

        # Core layers
        gas = real_no2 if real_no2.any() else layers["no2"]
        so2 = real_so2 if real_so2.any() else layers.get("so2", gas)
        o3 = layers.get("o3", gas)
        aerosol = real_aod if real_aod.any() else layers["aerosol"]
        fire_smoke = layers["smoke"]
        dust = real_dust if real_dust.any() else layers["dust"]
        fire_points = []
        hazard_events = []
        satellite_status = []
        last_updated = None

        live = fetch_live_snapshot(self.data_dir)
        live_has_data = bool(live) and bool(live.get("has_live") or live.get("hazard_events") or live.get("fire_points"))
        if live and live_has_data:
            live_no2 = np.array(live.get("no2", []))
            live_so2 = np.array(live.get("so2", []))
            live_o3 = np.array(live.get("o3", []))
            live_smoke = np.array(live.get("smoke", []))
            if live_no2.any():
                gas = live_no2
            if live_so2.any():
                so2 = live_so2
            if live_o3.any():
                o3 = live_o3
            if live_smoke.any():
                fire_smoke = live_smoke
            fire_points = live.get("fire_points", [])
            hazard_events = live.get("hazard_events", [])
            satellite_status = live.get("satellite_status", [])
            last_updated = live.get("timestamp")
        elif self.live_only:
            raise RuntimeError(
                "Live data unavailable. Check API credentials or connectivity. "
                "Disable live-only mode to allow simulation fallback."
            )

        # Anomaly estimators
        gas = smooth(gas, sigma=1.0)
        so2 = smooth(so2, sigma=1.0)
        o3 = smooth(o3, sigma=1.0)
        fire_smoke = smooth(fire_smoke, sigma=1.0)
        dust = smooth(dust, sigma=1.0)

        gas_anom = self.gas_detector.predict_probability_map(gas)
        smoke_anom = self.gas_detector.predict_probability_map(fire_smoke)
        dust_anom = self.gas_detector.predict_probability_map(dust)

        recon_err = self.autoencoder.reconstruction_error(aerosol)
        recon_norm = (recon_err - recon_err.min()) / (np.ptp(recon_err) + 1e-6)

        flat_features = np.stack(
            [
                gas.flatten(),
                so2.flatten(),
                o3.flatten(),
                aerosol.flatten(),
                fire_smoke.flatten(),
                dust.flatten(),
            ],
            axis=1,
        )
        iso_labels = self.iso_forest.fit_predict(flat_features)
        iso_scores = (iso_labels == -1).astype(float).reshape(gas.shape)

        anomaly_probability = np.clip(
            0.35 * gas_anom + 0.2 * recon_norm + 0.2 * smoke_anom + 0.15 * dust_anom + 0.1 * iso_scores,
            0.0,
            1.0,
        )
        anomaly_probability = smooth(anomaly_probability, sigma=1.2)

        combined_hazard = np.clip(
            0.25 * gas + 0.2 * so2 + 0.15 * o3 + 0.15 * aerosol + 0.1 * dust + 0.15 * fire_smoke,
            0.0,
            1.0,
        )
        combined_hazard = smooth(combined_hazard, sigma=1.2)

        fused = self.fusion_engine.fuse(layers)

        # Plume tracking using pseudo-temporal fused frames (shifted snapshots)
        seq = [
            np.roll(fused, shift=-1, axis=0),
            np.roll(fused, shift=(0, 0), axis=(0, 1)),
            np.roll(fused, shift=1, axis=1),
        ]
        plume = track_plume(seq, threshold=0.55, wind_direction=215, wind_speed=35.0)
        plume["speed_kmh"] = round(plume["speed_px_per_step"] * 50, 2)  # rough pixel-to-km/h estimate
        plume.setdefault("origin", "Inferred source cell")
        wind_field = generate_wind_field(fused.shape, seed=42)
        if live and live.get("wind"):
            direction = float(live["wind"].get("wind_direction", 180.0))
            speed = float(live["wind"].get("wind_speed", 10.0))
            wind_field["direction"] = np.full(fused.shape, direction)
            wind_field["speed"] = np.full(fused.shape, speed)
            wind_field["u"] = np.cos(np.radians(direction)) * speed
            wind_field["v"] = np.sin(np.radians(direction)) * speed
        wind_lat = np.linspace(-50, 70, fused.shape[0])
        wind_lon = np.linspace(-130, 140, fused.shape[1])
        wind_lat_mesh, wind_lon_mesh = np.meshgrid(wind_lat, wind_lon, indexing="ij")
        # Gaussian plume from detected source if any
        industrial_sources = detect_sources(fused, threshold=0.7)
        if industrial_sources:
            src = industrial_sources[0]
            plume_grid = gaussian_plume(src["col"], src["row"], emission_rate=10, wind_speed=float(wind_field["speed"].mean()), stack_height=60, grid_shape=fused.shape)
        else:
            plume_grid = fused
        advected = advect_pollution(plume_grid, wind_field, diffusion_sigma=1.0, dt_hours=1.0)
        combined_hazard = np.clip(combined_hazard + advected, 0, 1)
        plume["trajectory24h"] = forward_trajectory(plume["trajectory"][-1]["lat"], plume["trajectory"][-1]["lon"], wind_field["direction"].mean(), wind_field["speed"].mean(), hours=24)

        # Digital twin simulation
        twin = AtmosphereTwin(combined_hazard, TwinConfig())
        twin_forecast = twin.simulate(steps=24)

        # Hazard index and anomalies
        hazard_score_grid = hazard_score(gas, so2, o3, aerosol=aerosol, dust=dust, smoke=fire_smoke)
        hazard_idx = 100 * np.clip(
            0.35 * gas
            + 0.25 * so2
            + 0.15 * aerosol
            + 0.15 * dust
            + 0.10 * fire_smoke,
            0,
            1,
        )
        hazard_idx = smooth(hazard_idx, sigma=1.2)
        save_hazard_layer(hazard_idx, Path("output/hazard_index.npy"))
        anomalies = detect_anomalies(layers, Path("alerts/anomaly_alerts.json"))
        global_alerts = build_alerts(anomalies, hazard_idx, {"no2": gas, "so2": so2, "o3": o3}, Path("alerts/global_alerts.json"))
        severe_alerts = [a for a in global_alerts if a["hazard_level"] == "SEVERE"]
        for alert in severe_alerts[:5]:
            send_email(alert); send_sms(alert); send_webhook(alert)

        # Swath-like point extraction and interpolation
        h, w = gas.shape
        lats = np.linspace(-50, 70, h)
        lons = np.linspace(-130, 140, w)
        lon_mesh, lat_mesh = np.meshgrid(lons, lats)
        swath_points = {
            "lat": lat_mesh.ravel(),
            "lon": lon_mesh.ravel(),
            "no2": gas.ravel(),
        }
        interp_grid = interpolate(swath_points["lat"], swath_points["lon"], swath_points["no2"])
        save_interpolation(interp_grid, Path("output/interpolated_pollution_grid.npy"))

        hazard_score_grid = hazard_score(gas, so2, o3, aerosol=aerosol, dust=dust, smoke=fire_smoke)
        city_risks = compute_city_risk(hazard_score_grid, dust, fire_smoke, WORLD_BOUNDS, Path("output/city_risk_scores.json"))
        hotspots = top_hotspots(hazard_score_grid, top_n=5)
        population_density = load_population(Path("data/demo/population_density_world.tif"))
        exposure = population_exposure(hazard_score_grid, population_density)
        env_alerts = generate_environmental_alerts(
            gas,
            so2,
            fire_smoke,
            anomaly_probability,
            hazard_idx,
            pop_grid=population_density,
            wind_speed=float(wind_field["speed"].mean()),
        )
        plume_paths = multi_horizon_paths(plume["trajectory"][-1]["lat"], plume["trajectory"][-1]["lon"], plume.get("heading_deg", 0), plume.get("speed_kmh", 10))
        source_attr = classify_source(gas, so2, aerosol, dust)
        # classifier returns dict; ensure compatibility if tuple
        if isinstance(source_attr, dict):
            source_label, source_conf = source_attr["source"], source_attr["confidence"]
            source_ranked = source_attr.get("ranked", [])
        else:
            source_label, source_conf = source_attr
            source_ranked = []
        # satellite orbit tracks (synthetic sinusoidal)
        lon_track = np.linspace(-180, 180, 120)
        orbit1 = [{"lat": 50 * np.sin(np.radians(lon)), "lon": lon} for lon in lon_track]
        orbit2 = [{"lat": 30 * np.sin(np.radians(lon + 45)), "lon": lon} for lon in lon_track]

        # Time frames for slider (past48, past24, now, +24, +48, +72)
        frames = []
        offsets = [-72, -48, -24, 0, 24, 48, 72]
        for off in offsets:
            label = f"{'+' if off>=0 else ''}{off}h"
            frame_grid = np.roll(combined_hazard, shift=int(off/24), axis=0)
            frames.append({"label": label, "grid": frame_grid.tolist()})

        # Pollution forecast from synthetic/real 3-day stack
        no2_series = [np.roll(gas, shift=s, axis=0) for s in [-1, 0, 1]]
        so2_series = [np.roll(so2, shift=s, axis=1) for s in [-1, 0, 1]]
        o3_series = [np.roll(o3, shift=s, axis=1) for s in [-1, 0, 1]]
        forecasts = forecast_all({"no2": no2_series, "so2": so2_series, "o3": o3_series}, Path("output"))
        predicted_no2 = forecasts["no2"]
        twin_future = forecast_digital_twin(combined_hazard)
        hazard_forecasts = forecast_horizons(combined_hazard)

        # Risk index
        global_index = global_risk_index(gas, aerosol, dust, fire_smoke)
        top_regions = top_hazard_regions(combined_hazard, top_n=10)

        risk_table = self.risk_predictor.predict_cities(
            [
                ("Cairo", 30.0444, 31.2357),
                ("Los Angeles", 34.05, -118.25),
                ("Beijing", 39.9042, 116.4074),
                ("Riyadh", 24.7136, 46.6753),
                ("Delhi", 28.7041, 77.1025),
            ],
            combined_hazard.mean(),
            dust.mean(),
        )

        alerts = generate_alerts(gas_anom, smoke_anom, dust_anom, recon_norm)
        combined_alerts = env_alerts + alerts
        log_alerts(alerts, self.data_dir / "alerts.log")

        timeline = self._build_timeline(anomaly_probability)
        cascades = detect_cascades(fire_smoke, gas, aerosol)

        forecast = self.forecast_engine.forecast(
            series=(combined_hazard.mean() + 0.05 * np.sin(np.linspace(0, 3.14, 24))).tolist(),
            horizon_steps=36,
        )

        risk_trend = [
            round(float(global_index * (0.92 + 0.01 * i) / 100), 2)
            for i in range(1, 8)
        ]  # pseudo daily trend in 0-1

        explanation = explain_event(alerts, plume, cascades)
        explanation = explain_event(alerts, plume, cascades, source_label, source_conf, exposure)

        generate_report(
            {
                "hazard_index": hazard_idx,
                "gas_layers": {"no2": gas, "so2": so2, "o3": o3},
                "anomalies": anomalies,
                "sources": [
                    "Sentinel-5P (NO2 / SO2 / O3)",
                    "MODIS Smoke Detection",
                    "NOAA Dust Monitoring",
                ],
            },
            Path("reports/environmental_report.pdf"),
        )

        mode = "Satellite Data" if last_updated else "Simulation"
        satellite_feeds = [
            {
                "name": s.get("name", "Source"),
                "detail": s.get("status", "Unknown"),
                "update": s.get("last_update", "--"),
                "confidence": 0.85 if s.get("status") == "OK" else 0.6,
            }
            for s in (satellite_status or [])
        ]
        result = {
            "meta": grid_meta,
            "gas_anomaly": gas_anom,
            "smoke_anomaly": smoke_anom,
            "dust_anomaly": dust_anom,
            "recon_anomaly": recon_norm,
            "iso_anomaly": iso_scores,
            "anomaly_probability": anomaly_probability,
            "combined_hazard": combined_hazard,
            "risk_table": risk_table,
            "alerts": combined_alerts,
            "global_risk_index": global_index,
            "top_regions": top_regions,
            "timeline": timeline,
            "cascades": cascades,
            "forecast": forecast,
            "risk_trend": risk_trend,
            "fused_layer": fused,
            "plume": plume,
            "twin_forecast": twin_forecast,
            "twin_future": {k: v.tolist() for k, v in twin_future.items()},
            "explanation": explanation,
            "hazard_index_layer": hazard_idx,
            "anomaly_alerts": anomalies,
            "global_alerts": global_alerts,
            "predicted_no2": predicted_no2,
            "hazard_forecasts": {k: v.tolist() for k, v in hazard_forecasts.items()},
            "no2_layer": gas,
            "so2_layer": so2,
            "o3_layer": o3,
            "hazard_score_grid": hazard_score_grid,
            "city_risks": city_risks,
            "hazard_formula": FORMULA_TEXT,
            "swath_points": [
                {"lat": float(lat), "lon": float(lon), "value": float(val)}
                for lat, lon, val in zip(swath_points["lat"][::30], swath_points["lon"][::30], swath_points["no2"][::30])
            ],
            "hotspots": hotspots,
            "time_frames": frames,
            "source_label": source_label,
            "source_confidence": source_conf,
            "exposure": {
                "estimated_population": exposure.get("exposed_population", exposure.get("estimated_population", 0)),
                "high_exposure_population": exposure.get("high_risk_population", exposure.get("high_exposure_population", 0)),
            },
            "plume_paths": plume_paths,
            "wind_field": {
                "lat": wind_lat_mesh.ravel().tolist(),
                "lon": wind_lon_mesh.ravel().tolist(),
                "dir": wind_field["direction"].ravel().tolist(),
            },
            "source_ranked": source_ranked,
            "orbits": {"sentinel": orbit1, "modis": orbit2},
            "last_updated": last_updated,
            "mode": mode,
            "fire_points": fire_points,
            "hazard_events": hazard_events,
            "satellite_status": satellite_status,
            "satellite_feeds": satellite_feeds,
        }

        self._persist(result)
        return result

    def _persist(self, result: Dict) -> None:
        out_path = self.data_dir / "demo_result.json"
        serializable = result.copy()
        for key in [
            "gas_anomaly",
            "smoke_anomaly",
            "dust_anomaly",
            "recon_anomaly",
            "iso_anomaly",
            "anomaly_probability",
            "combined_hazard",
            "fused_layer",
            "twin_forecast",
            "hazard_index_layer",
            "predicted_no2",
            "no2_layer",
            "so2_layer",
            "o3_layer",
            "hazard_score_grid",
        ]:
            serializable[key] = result[key].tolist()
        out_path.write_text(json.dumps(serializable, indent=2))

    def _build_timeline(self, anomaly: np.ndarray) -> List[Dict]:
        events = []
        h, w = anomaly.shape
        indices = np.argpartition(anomaly.flatten(), -8)[-8:]
        lats = np.linspace(-50, 70, h)
        lons = np.linspace(-130, 140, w)
        for k, idx in enumerate(indices):
            i, j = divmod(idx, w)
            events.append(
                {
                    "timestamp": f"T+{k*3}h",
                    "location": f"{lats[i]:.1f}°, {lons[j]:.1f}°",
                    "hazard": "Atmospheric anomaly",
                    "risk": round(float(anomaly[i, j]), 2),
                }
            )
        return sorted(events, key=lambda e: e["risk"], reverse=True)


__all__ = ["DemoPipeline"]
