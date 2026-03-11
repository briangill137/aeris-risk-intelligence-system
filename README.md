# AERIS – Atmospheric Environmental Risk Intelligence System

Research-grade demo for satellite-informed atmospheric hazard intelligence.

## Quickstart (demo mode)

```bash
python -m venv .venv
source .venv/Scripts/activate  # Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -r requirements.txt
python main.py --demo --port 8050
```

Then open http://localhost:8050.

## Live data keys (optional)
Copy `.env.example` to `.env` and fill in your keys locally. The `.env` file is gitignored.

Required for live satellite feeds:
- `NASA_FIRMS_API_KEY`
- `OPENAQ_API_KEY`
- `COPERNICUS_USER`
- `COPERNICUS_PASSWORD`
- `NOAA_AIR_QUALITY_API_KEY` (or `AIRNOW_API_KEY`)

Copernicus uses OAuth token flow. You can also set:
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
- Ingests Sentinel-5P / Sentinel-3 / MODIS / NOAA-style rasters via NetCDF/GeoTIFF when present; caches processed layers.
- Generates synthetic rasters for demo when real data is absent.
- Runs AI modules (gas anomaly detector, autoencoder, isolation forest) to create anomaly probability maps and chemical event detection.
- Multi-satellite fusion engine aligns gases/aerosols/smoke/dust into a unified analysis layer.
- Pollution plume tracking extracts trajectory, heading, and speed from fused frames.
- Simplified atmospheric digital twin simulates hazard spread scenarios.
- Computes Global Atmospheric Risk Index (0–100), top hazard regions, city-level risks, hazard cascades, and forecast trends (24–72h).
- Emits automated alerts and event timeline; logs to `data/demo/alerts.log`.
- Serves a Dash dashboard with Leaflet overlays, Plotly research panels, government intelligence cards, and forecast/timeline visuals.
- Optional FastAPI backend (`uvicorn api.server:app --reload`) to expose latest outputs.

## Key folders
- `ai/`: demo models, pipeline, synthetic data.
- `visualization/`: Plotly and map helpers.
- `dashboard/`: Dash UI + glassmorphism styling.
- `api/`: FastAPI server for programmatic access.
- `scripts/`: utilities (e.g., `scripts/fetch_samples.py`).
- `data/`: generated or downloaded sample rasters.

## Notes
- Models are lightweight CPU-friendly prototypes; swap with trained weights for production.
- Map uses OpenStreetMap tiles; add a Mapbox token in `dashboard/app.py` if desired.
- Demo synthetic data keeps size small; replace `data/demo/*.npy` with real geospatial rasters to see real signals.
- Forecast LSTM is illustrative; hook real temporal sequences for higher fidelity.

## Release notes
See `CHANGELOG.md`.
