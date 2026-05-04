from __future__ import annotations

import importlib

from fastapi.testclient import TestClient


class FakeRuntime:
    def __init__(self) -> None:
        self.predict_calls: list[tuple[str, int, str]] = []
        self.warmed = False

    def warm_default_city(self) -> None:
        self.warmed = True

    def predict(self, city: str, year: int, target_timestamp: str) -> list[dict[str, float | str]]:
        self.predict_calls.append((city, year, target_timestamp))
        return [{"h3": "8961892abcfffff", "p": 0.85, "d": 0.2, "u": 0.05}]


def load_main(monkeypatch):
    monkeypatch.setenv("HF_SECRET_TOKEN", "test-secret")
    monkeypatch.setenv("HF_SKIP_ARTIFACT_WARMUP", "1")

    import hf_inference.app.main as main

    main = importlib.reload(main)
    main.runtime_state.default_city = "bengaluru"
    main.runtime_state.loaded_years_by_city.clear()
    main.runtime_state.set_status("downloading_artifacts", None)
    main.set_runtime_for_testing(None)
    return main


def test_health_reports_downloading_status_without_artifact_warmup(monkeypatch):
    main = load_main(monkeypatch)

    with TestClient(main.app) as client:
        response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {
        "status": "downloading_artifacts",
        "city": "bengaluru",
        "loaded_years": [],
        "detail": "Warmup skipped by HF_SKIP_ARTIFACT_WARMUP",
    }


def test_predict_rejects_missing_and_invalid_bearer_tokens(monkeypatch):
    main = load_main(monkeypatch)
    main.set_runtime_for_testing(FakeRuntime())

    with TestClient(main.app) as client:
        missing_response = client.post(
            "/predict",
            json={"city": "bengaluru", "year": 2024, "target_timestamp": "2024-08-15T14:00:00Z"},
        )
        invalid_response = client.post(
            "/predict",
            headers={"Authorization": "Bearer wrong-secret"},
            json={"city": "bengaluru", "year": 2024, "target_timestamp": "2024-08-15T14:00:00Z"},
        )

    assert missing_response.status_code == 401
    assert invalid_response.status_code == 401


def test_predict_uses_injected_runtime_with_valid_bearer(monkeypatch):
    main = load_main(monkeypatch)
    fake_runtime = FakeRuntime()
    main.set_runtime_for_testing(fake_runtime)
    main.runtime_state.set_status("ready", "test runtime ready")

    with TestClient(main.app) as client:
        response = client.post(
            "/predict",
            headers={"Authorization": "Bearer test-secret"},
            json={"city": "Bengaluru", "year": 2024, "target_timestamp": "2024-08-15T14:00:00Z"},
        )

    assert response.status_code == 200
    assert response.json() == [{"h3": "8961892abcfffff", "p": 0.85, "d": 0.2, "u": 0.05}]
    assert fake_runtime.predict_calls == [("bengaluru", 2024, "2024-08-15T14:00:00Z")]
