"""Recorded model replay: serves predictions exported by tools/export_demo_scenario.py.

Each scenario folder holds manifest.json plus hours/<UTC>.json, produced by running the
deployed checkpoint on the Jupyter GPU server. Nothing here runs the model; it replays
real model outputs so a demo works offline and returns identical maps after a restart.

Scenario root: $URBANFLOW_SCENARIO_DIR, default <repo>/local_stage/data/demo_scenarios.
"""
from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path
from typing import Optional

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_SCENARIO_DIR = REPO_ROOT / "local_stage" / "data" / "demo_scenarios"

router = APIRouter()


def scenario_root() -> Path:
    return Path(os.environ.get("URBANFLOW_SCENARIO_DIR", DEFAULT_SCENARIO_DIR))


def _normalise_ts(value: str) -> str:
    """Accept '2025-10-22T09:30:00Z', '...+00:00' or naive (treated as UTC)."""
    try:
        dt = datetime.fromisoformat(value.strip().replace("Z", "+00:00"))
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=f"Bad target_timestamp {value!r}: use ISO-8601 UTC.") from exc
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _pick_baseline(hours: list[dict]) -> Optional[str]:
    """Calmest hour before the peak (lowest mean probability): the 'dry' reference for change maps."""
    peak_i = next((i for i, h in enumerate(hours) if h.get("is_peak")), len(hours) - 1)
    before = hours[: peak_i + 1] or hours
    return min(before, key=lambda h: h["mean_p"])["timestamp_utc"] if before else None


@lru_cache(maxsize=1)
def load_scenarios() -> dict[str, dict]:
    root = scenario_root()
    scenarios: dict[str, dict] = {}
    if not root.is_dir():
        return scenarios
    for manifest_path in sorted(root.glob("*/manifest.json")):
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest.get("kind") != "recorded_model_replay":
            continue
        sid = manifest_path.parent.name
        hours = manifest["hours"]
        scenarios[sid] = {
            "id": sid,
            "dir": manifest_path.parent,
            "manifest": manifest,
            "baseline_utc": _pick_baseline(hours),
            "by_ts": {h["timestamp_utc"]: h for h in hours},
        }
    return scenarios


@lru_cache(maxsize=256)
def _load_hour(sid: str, ts: str) -> tuple[dict, ...]:
    sc = load_scenarios()[sid]
    rows = json.loads((sc["dir"] / sc["by_ts"][ts]["file"]).read_text(encoding="utf-8"))
    return tuple(rows)


def _default_scenario(city: str) -> Optional[str]:
    """Widest scenario for the city (most hours)."""
    matches = [s for s in load_scenarios().values() if s["manifest"]["city"] == city]
    return max(matches, key=lambda s: len(s["manifest"]["hours"]))["id"] if matches else None


def _public(sc: dict) -> dict:
    m = sc["manifest"]
    return {
        "id": sc["id"],
        "kind": m["kind"],
        "city": m["city"],
        "source": m.get("source"),
        "model_id": m["model_id"],
        "checkpoint_sha256": m.get("checkpoint_sha256"),
        "scaler_fit_years": m.get("scaler_fit_years"),
        "num_hexes": m.get("num_hexes"),
        "peak_utc": m.get("peak_timestamp_utc"),
        "baseline_utc": sc["baseline_utc"],
        "fields": m.get("fields"),
        "hours": [
            {k: h.get(k) for k in ("timestamp_utc", "observed_flooded_hexes", "predicted_hexes_p_ge_0_5",
                                   "mean_p", "max_p", "mean_u", "is_peak", "rain_city_mean_z")}
            for h in m["hours"]
        ],
    }


@router.get("/health")
def health():
    scenarios = load_scenarios()
    return {
        "status": "ok" if scenarios else "no_scenarios",
        "mode": "recorded_model_replay",
        "scenario_dir": str(scenario_root()),
        "scenarios": sorted(scenarios),
    }


@router.get("/scenarios")
def list_scenarios(city: Optional[str] = None):
    items = [_public(s) for s in load_scenarios().values() if city is None or s["manifest"]["city"] == city.lower()]
    items.sort(key=lambda s: -len(s["hours"]))
    return {"scenarios": items}


class PredictRequest(BaseModel):
    city: str
    target_timestamp: str
    year: Optional[int] = None
    scenario_id: Optional[str] = None


@router.post("/predict")
def predict(req: PredictRequest):
    city = req.city.lower()
    sid = req.scenario_id or _default_scenario(city)
    scenarios = load_scenarios()
    if sid is None or sid not in scenarios:
        raise HTTPException(status_code=404, detail=f"No recorded scenario for city '{city}'.")
    sc = scenarios[sid]
    if sc["manifest"]["city"] != city:
        raise HTTPException(status_code=400, detail=f"Scenario '{sid}' is for {sc['manifest']['city']}, not {city}.")
    ts = _normalise_ts(req.target_timestamp)
    if ts not in sc["by_ts"]:
        raise HTTPException(
            status_code=404,
            detail={"message": f"{ts} is not in scenario '{sid}'.", "available": list(sc["by_ts"])},
        )
    rows = _load_hour(sid, ts)
    base = {r["h3"]: r["p"] for r in _load_hour(sid, sc["baseline_utc"])} if sc["baseline_utc"] else {}
    # dp = change in flood probability vs the scenario's calm baseline hour
    return [{**r, "dp": round(r["p"] - base.get(r["h3"], r["p"]), 4)} for r in rows]
