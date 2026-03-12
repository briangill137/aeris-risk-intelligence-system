# AERIS – Atmospheric Environmental Risk Intelligence System

Research-grade atmospheric intelligence platform for satellite-informed hazard monitoring, AI-driven forecasting, and decision support.

## v2.0.2 highlights
- City Intelligence (search any city, live weather + air chemistry, risk forecast, health guidance, wildfire risk, rain washout).
- Continuous training pipelines for City Intel and global hazard event classification.
- Public data ingestion from NASA FIRMS, OpenAQ, NOAA Air Quality, and Copernicus (when available).
- Live hazard monitoring with timeline analytics, risk index, plume trajectories, and alerts.
- FastAPI endpoints for programmatic access.

## Quickstart (demo mode)
```bash
python -m venv .venv
source .venv/Scripts/activate  # Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -r requirements.txt
python main.py --demo --port 8050
```
Open http://localhost:8050.

## Live data keys (optional)
Copy `.env.example` to `.env` and fill in your keys locally. The `.env` file is gitignored.

Required for live satellite feeds:
- `NASA_FIRMS_API_KEY`
- `OPENAQ_API_KEY`
- `COPERNICUS_USER`
- `COPERNICUS_PASSWORD`
- `NOAA_AIR_QUALITY_API_KEY` (or `AIRNOW_API_KEY`)

Copernicus OAuth flow (optional):
- `COPERNICUS_CLIENT_ID`
- `COPERNICUS_CLIENT_SECRET`
- `COPERNICUS_TOTP` (if 2FA enabled)

Example (PowerShell):
```powershell
$env:NASA_FIRMS_API_KEY="your_key"
$env:OPENAQ_API_KEY="your_key"
$env:COPERNICUS_USER="email"
$env:COPERNICUS_PASSWORD="password"
$env:NOAA_AIR_QUALITY_API_KEY="your_key"
```

## What it does
- Ingests Sentinel-5P / MODIS / NOAA-style rasters via NetCDF/GeoTIFF when present; caches processed layers.
- Falls back to synthetic rasters for demo when real data is absent.
- Runs anomaly detection (Z-score + isolation forest) to generate anomaly probability maps and chemical event signals.
- Fuses gases, aerosols, smoke, and dust into a unified hazard index (0–100) with temporal change detection.
- Tracks plume trajectories with wind-driven advection and simplified dispersion.
- Produces 6h/24h/72h forecasts and digital-twin style hazard spread simulations.
- Estimates population exposure and city-level risk scoring.
- Emits structured alerts, event timeline, and AI hazard explanations with confidence.
- Serves a Dash dashboard (Leaflet + Plotly) and a FastAPI backend for external clients.

## Key folders
- `ai/`: demo models, pipeline, synthetic data.
- `core/`: live data pipeline, training jobs, city intel engine.
- `analysis/`: hazard index, temporal change detection, exposure models.
- `dashboard/`: Dash UI + glassmorphism styling.
- `api/`: FastAPI server for programmatic access.
- `scripts/`: data collection + model training utilities.
- `data/`: generated or downloaded sample rasters.
- `paper/`: IEEE-style research paper (LaTeX).

## Training pipelines
City Intelligence:
- Train: `python scripts/train_city_intel.py`
- Live training task runs in background (configurable)
  - `CITY_INTEL_TRAIN_CITY_COUNT` (default 3)
  - `CITY_INTEL_TRAIN_MIN_SAMPLES` (default 200)
  - `CITY_INTEL_TRAIN_INTERVAL_MIN` (default 360)

Global hazard event model:
- One-shot collection + training: `python scripts/collect_public_data.py`
- Background interval:
  - `GLOBAL_TRAIN_INTERVAL_MIN` (default 720)
- Data collection tuning:
  - `FIRMS_BBOX` (default global)
  - `FIRMS_DAYS` (default 1)
  - `FIRMS_PRODUCTS` (default MODIS_NRT,VIIRS_SNPP_NRT,VIIRS_NOAA20_NRT)
  - `NOAA_AIR_QUALITY_BBOX` (default US bbox)

## API (FastAPI)
Start:
```bash
uvicorn api.server:app --reload
```
Endpoints (examples):
- `/api/hazard/live`
- `/api/hazard/forecast`
- `/api/hazard/events`
- `/api/city-risk`
- `/api/pollution-trends`
- `/api/alerts/live`

## Notes
- Models are lightweight CPU-friendly prototypes; swap with trained weights for production.
- Map uses OpenStreetMap tiles; add a Mapbox token in `dashboard/app.py` if desired.
- Demo synthetic data keeps size small; replace `data/demo/*.npy` with real geospatial rasters to see real signals.
- Health guidance is informational only; not medical advice.

## Release notes
See `CHANGELOG.md`.
