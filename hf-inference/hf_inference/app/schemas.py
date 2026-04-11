from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class PredictRequest(BaseModel):
    city: str = Field(min_length=1)
    year: int = Field(ge=2000, le=2100)
    target_timestamp: str


class PredictionRow(BaseModel):
    h3: str
    p: float
    d: float
    u: float


class HealthResponse(BaseModel):
    status: Literal["downloading_artifacts", "ready", "error"]
    city: str
    loaded_years: list[int] = []
    detail: str | None = None
