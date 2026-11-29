from fastapi.testclient import TestClient

from api.index import app
from src.train import clean_data, generate_synthetic_data

client = TestClient(app)


def sample_payload():
    return {"age": 21, "gender": "Female", "country": "India", "academic_level": "Undergraduate",
            "most_used_platform": "YouTube", "purpose_of_use": "Education", "avg_daily_usage_hours": 3.2,
            "daily_unlocks": 72, "study_hours": 5.5, "physical_activity_hours": 1.2,
            "sleep_hours_per_night": 7.7, "stress_level": "Low"}


def test_synthetic_generator_and_cleaning():
    raw = generate_synthetic_data()
    cleaned, report = clean_data(raw)
    assert raw.shape == (5000, 13)
    assert report["negative_activity_values_fixed"] == 1
    assert cleaned["physical_activity_hours"].min() >= 0


def test_homepage_and_health():
    assert client.get("/").status_code == 200
    result = client.get("/api/health")
    assert result.status_code == 200
    assert result.json()["model_loaded"] is True


def test_valid_prediction_is_bounded():
    result = client.post("/api/predict", json=sample_payload())
    assert result.status_code == 200
    body = result.json()
    assert 0 <= body["predicted_mental_health_score"] <= 100
    assert body["status"] and body["recommendation"] and body["notice"]


def test_out_of_range_input_is_rejected():
    payload = sample_payload()
    payload["sleep_hours_per_night"] = 30
    assert client.post("/api/predict", json=payload).status_code == 422
