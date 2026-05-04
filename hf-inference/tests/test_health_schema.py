from hf_inference.app.schemas import HealthResponse


def test_health_schema_accepts_expected_states():
    payload = HealthResponse(status="downloading_artifacts", city="bengaluru", loaded_years=[], detail=None)
    assert payload.status == "downloading_artifacts"
