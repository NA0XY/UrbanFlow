from __future__ import annotations

import asyncio
import os
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path

import h3
from fastapi import APIRouter, Depends, HTTPException, Security
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from pydantic import BaseModel

from ..core.config_loader import load_cities_config
from ..services.cache import get_cached, set_cached
from ..services.inference import InferenceService
from data_pipeline.outcome_collector import label_event

router = APIRouter()
security = HTTPBearer(auto_error=False)


@lru_cache(maxsize=1)
def get_city_config():
    return load_cities_config()


def verify_token(
    credentials: HTTPAuthorizationCredentials = Security(security),
) -> str:
    expected = os.environ.get("ADMIN_TOKEN") or os.environ.get("MONITOR_TOKEN")
    if not expected:
        raise HTTPException(status_code=503, detail="Admin token not configured.")
    provided = credentials.credentials if credentials is not None else None
    if provided != expected:
        raise HTTPException(status_code=401, detail="Invalid token")
    return provided


def build_geojson_from_predictions(
    hex_ids: list,
    flood_probs: list,
    uncertainties: list,
    calibrated_probs: list | None = None,
) -> dict:
    features = []
    calibrated_probs = calibrated_probs or flood_probs
    for hex_id, prob, unc, cal_prob in zip(hex_ids, flood_probs, uncertainties, calibrated_probs):
        boundary = h3.cell_to_boundary(hex_id)
        coordinates = [[lng, lat] for lat, lng in boundary]
        if coordinates[0] != coordinates[-1]:
            coordinates.append(coordinates[0])
        features.append({
            "type": "Feature",
            "geometry": {"type": "Polygon", "coordinates": [coordinates]},
            "properties": {
                "hex_id": hex_id,
                "flood_prob": round(prob, 4),
                "uncertainty": round(unc, 4),
                "calibrated_prob": round(cal_prob, 4),
            },
        })
    return {"type": "FeatureCollection", "features": features}


_inference_service = InferenceService()


@router.get("/predict/{city_name}")
async def predict(city_name: str):
    city_key = city_name.lower()
    cities = get_city_config()

    if city_key not in cities:
        raise HTTPException(status_code=404, detail=f"City '{city_name}' is not supported.")

    city_cfg = cities[city_key]
    timestamp_hour = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H")
    cached = get_cached(city_key, timestamp_hour)
    if cached:
        return cached

    loop = asyncio.get_event_loop()
    try:
        result = await loop.run_in_executor(
            None,
            _run_inference,
            city_key,
            city_cfg,
        )
    except NotImplementedError as exc:
        raise HTTPException(status_code=501, detail=str(exc))
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Inference failed: {str(exc)}")

    geojson = build_geojson_from_predictions(
        result["hex_ids"],
        result["flood_prob"],
        result["uncertainty"],
        result.get("calibrated_prob"),
    )
    set_cached(city_key, timestamp_hour, geojson)
    return geojson


def _run_inference(city_key: str, city_cfg: dict) -> dict:
    """Synchronous inference worker. Runs in executor thread."""
    raise NotImplementedError(
        "Data loading for live inference not yet implemented. "
        "Implement graph loading from city_cfg in _run_inference()."
    )


class LabelEventRequest(BaseModel):
    hex_id: str
    timestamp: str
    confirmed_flood: bool
    source: str


@router.post("/admin/label_event")
def admin_label_event(
    payload: LabelEventRequest,
    token: str = Depends(verify_token),
):
    _ = token
    output_dir = Path(os.environ.get("URBANFLOW_LABEL_DIR", Path.cwd() / "runtime_labels"))
    output_dir.mkdir(parents=True, exist_ok=True)
    label_event(
        hex_id=payload.hex_id,
        timestamp=payload.timestamp,
        confirmed_flood=payload.confirmed_flood,
        source=payload.source,
        output_dir=output_dir,
    )
    return {"status": "ok", "saved_to": str(output_dir)}
