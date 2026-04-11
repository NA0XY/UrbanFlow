from __future__ import annotations

from pathlib import Path

import pytest
from fastapi import HTTPException

from hf_inference.app import service
from hf_inference.app.service import InferenceRuntime, load_torch_artifact
from hf_inference.app.state import runtime_state


def test_load_torch_artifact_forces_cpu_map_location(monkeypatch):
    calls = []

    def fake_load(path, **kwargs):
        calls.append((path, kwargs))
        return {"model_state": {}}

    monkeypatch.setattr(service.torch, "load", fake_load)

    payload = load_torch_artifact(Path("best_model.pt"), weights_only=False)

    assert payload == {"model_state": {}}
    assert calls[0][0] == Path("best_model.pt")
    assert calls[0][1]["map_location"].type == "cpu"
    assert calls[0][1]["weights_only"] is False


def test_resolve_timestamp_index_uses_latest_available_context():
    runtime = InferenceRuntime.__new__(InferenceRuntime)
    timestamps = [
        "2024-08-15T11:00:00Z",
        "2024-08-15T12:00:00Z",
        "2024-08-15T13:00:00Z",
        "2024-08-15T14:00:00Z",
    ]

    idx = runtime._resolve_timestamp_index(timestamps, "2024-08-15T13:30:00Z", seq_len=2)

    assert idx == 2


def test_resolve_timestamp_index_rejects_insufficient_history():
    runtime = InferenceRuntime.__new__(InferenceRuntime)

    with pytest.raises(HTTPException) as exc_info:
        runtime._resolve_timestamp_index(["2024-08-15T11:00:00Z"], "2024-08-15T11:00:00Z", seq_len=2)

    assert exc_info.value.status_code == 400
    assert "Insufficient historical context" in exc_info.value.detail


def test_predict_rejects_unsupported_city_before_artifact_lookup(monkeypatch):
    runtime = InferenceRuntime.__new__(InferenceRuntime)
    monkeypatch.setattr(service, "get_supported_cities", lambda: ["bengaluru"])
    runtime_state.set_status("ready", "test")
    runtime_state.model = object()

    with pytest.raises(HTTPException) as exc_info:
        runtime.predict("unknown-city", 2024, "2024-08-15T14:00:00Z")

    assert exc_info.value.status_code == 400
    assert "Unsupported city" in exc_info.value.detail
