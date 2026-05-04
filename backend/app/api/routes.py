from __future__ import annotations

import asyncio
import json
import os
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

import h3
from fastapi import APIRouter, Depends, HTTPException, Security
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from fastapi.responses import JSONResponse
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


class UpstreamWakingError(RuntimeError):
    def __init__(self, retry_in_ms: int, estimated_time: int | None = None):
        self.retry_in_ms = retry_in_ms
        self.estimated_time = estimated_time
        super().__init__("Inference upstream is warming up.")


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
    except UpstreamWakingError as exc:
        return JSONResponse(
            status_code=202,
            content={
                "status": "waking_up",
                "retry_in": exc.retry_in_ms,
                "estimated_time": exc.estimated_time,
            },
        )
    except HTTPException:
        raise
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
    _ = city_cfg
    worker_url = os.environ.get(
        "URBANFLOW_WORKER_URL",
        "https://urbanflow-api.successstairway52.workers.dev",
    ).rstrip("/")
    timeout_seconds = float(os.environ.get("URBANFLOW_WORKER_TIMEOUT_SECONDS", "30"))

    now_utc = datetime.now(timezone.utc).replace(minute=0, second=0, microsecond=0)
    payload = {
        "city": city_key,
        "year": int(now_utc.year),
        "target_timestamp": now_utc.strftime("%Y-%m-%dT%H:%M:%SZ"),
    }

    request = Request(
        url=f"{worker_url}/api/predict",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )

    try:
        with urlopen(request, timeout=timeout_seconds) as response:
            body = response.read().decode("utf-8")
            status = response.getcode()
    except HTTPError as exc:
        body = exc.read().decode("utf-8") if exc.fp else ""
        status = exc.code
    except URLError as exc:
        raise RuntimeError(f"Worker upstream unreachable: {exc.reason}") from exc

    parsed_body = None
    if body:
        try:
            parsed_body = json.loads(body)
        except json.JSONDecodeError:
            parsed_body = None

    if status == 202:
        retry_in = 5000
        estimated = None
        if isinstance(parsed_body, dict):
            retry_in = int(parsed_body.get("retry_in", retry_in))
            estimated_value = parsed_body.get("estimated_time")
            estimated = int(estimated_value) if estimated_value is not None else None
        raise UpstreamWakingError(retry_in_ms=retry_in, estimated_time=estimated)

    if status != 200:
        raise RuntimeError(f"Worker upstream failed with status {status}: {body}")

    if not isinstance(parsed_body, list):
        raise RuntimeError("Unexpected worker payload. Expected list of prediction rows.")

    hex_ids = [str(row.get("h3")) for row in parsed_body]
    flood_prob = [float(row.get("p", 0.0)) for row in parsed_body]
    uncertainty = [float(row.get("u", 0.0)) for row in parsed_body]

    return {
        "hex_ids": hex_ids,
        "flood_prob": flood_prob,
        "uncertainty": uncertainty,
        "calibrated_prob": flood_prob,
    }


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
