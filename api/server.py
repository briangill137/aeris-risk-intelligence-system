"""
Minimal FastAPI server that can serve latest hazard outputs.
Not automatically launched in demo; run `uvicorn api.server:app --reload`.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware

DATA_PATH = Path("data/demo/demo_result.json")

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


__all__ = ["app"]
