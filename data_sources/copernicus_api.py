"""
Copernicus Data Space API integration for Sentinel-5P products.
Uses OAuth token flow (password grant or client credentials).
Environment:
- COPERNICUS_USER / COPERNICUS_PASSWORD (password grant)
- Optional: COPERNICUS_TOTP (2FA)
- Optional: COPERNICUS_CLIENT_ID / COPERNICUS_CLIENT_SECRET (client credentials)
"""
from __future__ import annotations

import os
from datetime import datetime, timezone, timedelta
from pathlib import Path
from typing import Dict, List, Optional

import requests

CATALOG_URL = "https://catalogue.dataspace.copernicus.eu/odata/v1/Products"
TOKEN_URL = "https://identity.dataspace.copernicus.eu/auth/realms/CDSE/protocol/openid-connect/token"
DEFAULT_TIMEOUT = int(os.getenv("COPERNICUS_TIMEOUT", "20"))
_TOKEN_CACHE: dict = {}
_DISABLED = os.getenv("COPERNICUS_DISABLED", "").lower() in {"1", "true", "yes"}


def _auth() -> Optional[tuple[str, str]]:
    if _DISABLED:
        return None
    user = os.getenv("COPERNICUS_USER")
    password = os.getenv("COPERNICUS_PASSWORD")
    if not user or not password:
        return None
    return user, password


def _token_auth_headers() -> Optional[Dict[str, str]]:
    token = _get_access_token()
    if not token:
        return None
    return {"Authorization": f"Bearer {token}"}


def _get_access_token() -> Optional[str]:
    if _DISABLED:
        return None
    cached = _TOKEN_CACHE.get("token")
    expiry = _TOKEN_CACHE.get("expires_at")
    if cached and expiry and datetime.now(timezone.utc) < expiry:
        return cached

    client_id = os.getenv("COPERNICUS_CLIENT_ID")
    client_secret = os.getenv("COPERNICUS_CLIENT_SECRET")
    totp = os.getenv("COPERNICUS_TOTP")
    auth = _auth()

    data = {}
    if client_id and client_secret:
        data = {
            "grant_type": "client_credentials",
            "client_id": client_id,
            "client_secret": client_secret,
        }
    elif auth:
        user, password = auth
        data = {
            "grant_type": "password",
            "client_id": "cdse-public",
            "username": user,
            "password": password,
        }
        if totp:
            data["totp"] = totp
    else:
        return None

    try:
        response = None
        for attempt in range(2):
            response = requests.post(TOKEN_URL, data=data, timeout=DEFAULT_TIMEOUT)
            if response.status_code >= 400:
                if attempt == 1:
                    response.raise_for_status()
                continue
            break
        if response is None:
            return None
        payload = response.json()
        token = payload.get("access_token")
        expires_in = int(payload.get("expires_in", 900))
        if not token:
            return None
        _TOKEN_CACHE["token"] = token
        _TOKEN_CACHE["expires_at"] = datetime.now(timezone.utc) + timedelta(seconds=expires_in - 30)
        return token
    except Exception:
        return None


def _search_products(product_type: str, max_results: int = 1) -> List[Dict]:
    headers = _token_auth_headers()
    if not headers:
        return []
    query = {
        "$filter": f"contains(Name,'S5P') and contains(Name,'{product_type}')",
        "$orderby": "ContentDate/Start desc",
        "$top": str(max_results),
    }
    try:
        response = None
        for attempt in range(2):
            response = requests.get(CATALOG_URL, params=query, headers=headers, timeout=DEFAULT_TIMEOUT)
            if response.status_code >= 400:
                if attempt == 1:
                    response.raise_for_status()
                continue
            break
        if response is None:
            return []
        payload = response.json()
        return payload.get("value", [])
    except requests.HTTPError:
        return []


def _download_product(product_id: str, out_dir: Path) -> Optional[Path]:
    headers = _token_auth_headers()
    if not headers:
        return None
    out_dir.mkdir(parents=True, exist_ok=True)
    url = f"{CATALOG_URL}({product_id})/$value"
    try:
        response = requests.get(url, headers=headers, timeout=DEFAULT_TIMEOUT, stream=True)
        response.raise_for_status()
    except requests.HTTPError:
        return None
    filename = response.headers.get("Content-Disposition", "").split("filename=")[-1].strip('"')
    if not filename:
        filename = f"{product_id}.nc"
    path = out_dir / filename
    with path.open("wb") as f:
        for chunk in response.iter_content(chunk_size=1024 * 1024):
            if chunk:
                f.write(chunk)
    return path


def _fetch_product(product_type: str, out_dir: Path) -> Dict:
    products = _search_products(product_type)
    if not products:
        return {}
    latest = products[0]
    product_id = latest.get("Id")
    if not product_id:
        return {}
    path = _download_product(product_id, out_dir)
    return {
        "product_id": product_id,
        "name": latest.get("Name"),
        "timestamp": latest.get("ContentDate", {}).get("Start"),
        "path": str(path) if path else None,
    }


def fetch_no2_data(out_dir: Path) -> Dict:
    return _fetch_product("L2__NO2", out_dir)


def fetch_so2_data(out_dir: Path) -> Dict:
    return _fetch_product("L2__SO2", out_dir)


def fetch_ozone_data(out_dir: Path) -> Dict:
    return _fetch_product("L2__O3", out_dir)


def credentials_configured() -> bool:
    if _DISABLED:
        return False
    return _auth() is not None or (os.getenv("COPERNICUS_CLIENT_ID") and os.getenv("COPERNICUS_CLIENT_SECRET"))


def debug_status() -> Dict:
    headers = _token_auth_headers()
    if not headers:
        return {"ok": False, "error": "token unavailable"}
    query = {
        "$filter": "contains(Name,'S5P')",
        "$orderby": "ContentDate/Start desc",
        "$top": "1",
    }
    try:
        response = requests.get(CATALOG_URL, params=query, headers=headers, timeout=DEFAULT_TIMEOUT)
        return {
            "ok": response.status_code < 400,
            "status_code": response.status_code,
            "url": response.url,
        }
    except Exception as exc:
        return {"ok": False, "error": str(exc)}


__all__ = [
    "fetch_no2_data",
    "fetch_so2_data",
    "fetch_ozone_data",
    "credentials_configured",
    "debug_status",
]
