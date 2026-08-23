"""Tests covering data cleaning, inference contracts and the HTTP layer."""

import numpy as np
import pytest

from app import SAMPLE, app
from src.config import FEATURES, ZERO_AS_MISSING
from src.data import load_raw, mark_impossible_zeros
from src.predict import predict, validate


@pytest.fixture
def client():
    app.config.update(TESTING=True)
    return app.test_client()


# --- data cleaning -------------------------------------------------------


def test_raw_dataset_has_expected_shape():
    df = load_raw()
    assert df.shape == (768, 9)


def test_impossible_zeros_become_nan():
    raw = load_raw()
    cleaned = mark_impossible_zeros(raw)
    for column in ZERO_AS_MISSING:
        assert (raw[column] == 0).sum() > 0 or cleaned[column].isna().sum() == 0
        assert (cleaned[column] == 0).sum() == 0


def test_pregnancies_zeros_are_preserved():
    """A patient with zero pregnancies is real data, not a missing measurement."""
    raw = load_raw()
    cleaned = mark_impossible_zeros(raw)
    assert (cleaned["Pregnancies"] == 0).sum() == (raw["Pregnancies"] == 0).sum()
    assert cleaned["Pregnancies"].isna().sum() == 0


def test_outcome_is_untouched():
    raw = load_raw()
    cleaned = mark_impossible_zeros(raw)
    assert cleaned["Outcome"].equals(raw["Outcome"])


# --- validation ----------------------------------------------------------


def test_validate_accepts_numeric_strings():
    cleaned = validate({k: str(v) for k, v in SAMPLE.items()})
    assert set(cleaned) == set(FEATURES)
    assert all(isinstance(v, float) for v in cleaned.values())


@pytest.mark.parametrize(
    "override, fragment",
    [
        ({"Glucose": "not-a-number"}, "must be a number"),
        ({"Age": 500}, "between"),
        ({"BMI": ""}, "required"),
    ],
)
def test_validate_rejects_bad_input(override, fragment):
    with pytest.raises(ValueError, match=fragment):
        validate({**SAMPLE, **override})


# --- prediction ----------------------------------------------------------


def test_prediction_shape_and_ranges():
    result = predict(SAMPLE)
    assert result["label"] in {"Diabetic", "Not diabetic"}
    assert 0.0 <= result["probability"] <= 1.0
    assert result["positive"] == (result["probability"] >= result["threshold"])


def test_higher_glucose_never_lowers_risk():
    """Sanity check on the learned direction: glucose is the dominant risk driver."""
    probabilities = [
        predict({**SAMPLE, "Glucose": g})["probability"] for g in (80, 120, 160, 200)
    ]
    assert np.all(np.diff(probabilities) > 0)


# --- HTTP ----------------------------------------------------------------


def test_form_page_renders(client):
    assert client.get("/").status_code == 200


def test_health_endpoint(client):
    response = client.get("/health")
    assert response.status_code == 200
    assert response.get_json()["status"] == "ok"


def test_api_returns_prediction(client):
    response = client.post("/api/predict", json=SAMPLE)
    assert response.status_code == 200
    assert response.get_json()["label"] in {"Diabetic", "Not diabetic"}


def test_api_rejects_invalid_payload(client):
    response = client.post("/api/predict", json={"Glucose": 100})
    assert response.status_code == 400
    assert "error" in response.get_json()


def test_api_rejects_non_object_body(client):
    response = client.post("/api/predict", json=[1, 2, 3])
    assert response.status_code == 400
