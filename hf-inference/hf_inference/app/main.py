from __future__ import annotations

import asyncio

from fastapi import Depends, FastAPI

from .artifact_store import ArtifactStore
from .auth import verify_bearer_token
from .config import get_default_city
from .schemas import HealthResponse, PredictRequest
from .service import InferenceRuntime
from .state import runtime_state

app = FastAPI(title="UrbanFlow Hugging Face Inference")

runtime_state.default_city = get_default_city()
store = ArtifactStore()
runtime = InferenceRuntime(store)


async def warmup_task() -> None:
    try:
        runtime_state.set_status("downloading_artifacts", f"Preparing {runtime_state.default_city}")
        await asyncio.to_thread(runtime.warm_default_city)
        runtime_state.set_status("ready", f"{runtime_state.default_city} artifacts loaded")
    except Exception as exc:  # pragma: no cover - deployment specific
        runtime_state.set_status("error", str(exc))


@app.on_event("startup")
async def startup_event() -> None:
    asyncio.create_task(warmup_task())


@app.get("/health", response_model=HealthResponse)
async def health() -> HealthResponse:
    loaded_years = sorted(runtime_state.loaded_years_by_city.get(runtime_state.default_city, set()))
    return HealthResponse(
        status=runtime_state.status, city=runtime_state.default_city, loaded_years=loaded_years, detail=runtime_state.detail
    )


@app.post("/predict")
async def predict(request: PredictRequest, _token: str = Depends(verify_bearer_token)):
    rows = await asyncio.to_thread(
        runtime.predict,
        request.city.lower(),
        request.year,
        request.target_timestamp,
    )
    return rows
