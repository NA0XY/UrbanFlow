from __future__ import annotations

import asyncio
import os
from typing import Protocol

from fastapi import Depends, FastAPI, HTTPException
from fastapi.responses import JSONResponse

from .auth import verify_bearer_token
from .config import get_default_city, get_default_estimated_time_seconds
from .schemas import HealthResponse, PredictRequest
from .state import runtime_state


class RuntimeProtocol(Protocol):
    def warm_default_city(self) -> None: ...

    def predict(self, city: str, year: int, target_timestamp: str) -> list[dict[str, float | str]]: ...


app = FastAPI(title="UrbanFlow Hugging Face Inference")

runtime_state.default_city = get_default_city()
runtime: RuntimeProtocol | None = None


def create_runtime() -> RuntimeProtocol:
    from .artifact_store import ArtifactStore
    from .service import InferenceRuntime

    return InferenceRuntime(ArtifactStore())


def get_runtime() -> RuntimeProtocol:
    global runtime
    if runtime is None:
        runtime = create_runtime()
    return runtime


def set_runtime_for_testing(test_runtime: RuntimeProtocol | None) -> None:
    global runtime
    runtime = test_runtime


async def warmup_task() -> None:
    try:
        runtime_state.set_status("downloading_artifacts", f"Preparing {runtime_state.default_city}")
        await asyncio.to_thread(get_runtime().warm_default_city)
        runtime_state.set_status("ready", f"{runtime_state.default_city} artifacts loaded")
    except Exception as exc:  # pragma: no cover - deployment specific
        runtime_state.set_status("error", str(exc))


@app.on_event("startup")
async def startup_event() -> None:
    if os.environ.get("HF_SKIP_ARTIFACT_WARMUP", "").lower() in {"1", "true", "yes"}:
        runtime_state.set_status("downloading_artifacts", "Warmup skipped by HF_SKIP_ARTIFACT_WARMUP")
        return
    asyncio.create_task(warmup_task())


@app.get("/health", response_model=HealthResponse)
async def health() -> HealthResponse:
    loaded_years = sorted(runtime_state.loaded_years_by_city.get(runtime_state.default_city, set()))
    return HealthResponse(
        status=runtime_state.status, city=runtime_state.default_city, loaded_years=loaded_years, detail=runtime_state.detail
    )


@app.get("/")
async def root() -> dict[str, object]:
    loaded_years = sorted(runtime_state.loaded_years_by_city.get(runtime_state.default_city, set()))
    return {
        "service": "urbanflow-inference",
        "status": runtime_state.status,
        "city": runtime_state.default_city,
        "loaded_years": loaded_years,
        "health": "/health",
        "predict": "/predict",
    }


@app.post("/predict")
async def predict(request: PredictRequest, _token: str = Depends(verify_bearer_token)):
    if runtime_state.status != "ready":
        return JSONResponse(
            status_code=503,
            content={
                "error": "Model loading",
                "estimated_time": get_default_estimated_time_seconds(),
            },
        )

    try:
        rows = await asyncio.to_thread(
            get_runtime().predict,
            request.city.lower(),
            request.year,
            request.target_timestamp,
        )
        return rows
    except HTTPException as exc:
        if exc.status_code != 503:
            raise
        if isinstance(exc.detail, dict):
            payload = {**exc.detail}
        else:
            payload = {"error": "Model loading"}
        payload.setdefault("error", "Model loading")
        payload.setdefault("estimated_time", get_default_estimated_time_seconds())
        return JSONResponse(status_code=503, content=payload)
