"""Lightweight demo API: recorded model replay only (no torch, no cloud worker).

Run from the repo root:
    uvicorn backend.app.demo_main:app --port 8000
"""
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from .api.replay import router as replay_router

app = FastAPI(title="UrbanFlow Demo API (recorded model replay)")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)

app.include_router(replay_router, prefix="/api")


@app.get("/")
def read_root():
    return {"status": "ok", "service": "urbanflow-demo-api", "docs": "/docs"}
