# Changelog

## v2.0.2
- Added City Intelligence search with live weather, air chemistry, risk forecast, health guidance, wildfire risk, and rain outlook.
- Added City Intel training pipeline with model status tracking and background retraining.
- Added public-data collection + global hazard event training pipeline.
- Added OpenAQ v3 ingestion updates and improved NASA FIRMS product coverage.
- Added geocode-driven city risk expansion and interactive city risk tables.
- Added graph refresh scheduling for live dashboards.

## v2.0.1
- Added live-only mode (`--live-only`) to require real satellite data (no simulation fallback).
- Integrated Copernicus / NASA FIRMS / OpenAQ / NOAA live ingestion with caching and retries.
- Added satellite status feed, live/cached badge, and last-update tracking in the dashboard.
- Added global hazard events API endpoint (`/api/hazard/events`) and live alerts feed (`/api/alerts/live`).
- Added global hazard map tab with wind vectors, plume paths, and hazard event overlays.
- Added search-by-city/lat-lon + radius filtering for hazard events on maps.
- Improved glass UI styling for status panels, badges, and search controls.
