"""Unit and integration tests for features.py and the FastAPI inference service."""

from __future__ import annotations

import math
import sys
from pathlib import Path

import pandas as pd
import pytest
from fastapi.testclient import TestClient

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from api.main import app
from features import DERIVED_NUMERIC_FEATURES, add_physics_features


@pytest.fixture(scope="module")
def client() -> TestClient:
    with TestClient(app) as test_client:
        yield test_client


def test_add_physics_features_columns_and_values() -> None:
    raw = pd.DataFrame(
        [
            {
                "Type": "M",
                "Air temperature [K]": 298.1,
                "Process temperature [K]": 308.6,
                "Rotational speed [rpm]": 1551,
                "Torque [Nm]": 42.8,
                "Tool wear [min]": 10,
            }
        ]
    )
    enriched = add_physics_features(raw)

    # Original DataFrame must not be mutated
    for col in DERIVED_NUMERIC_FEATURES:
        assert col not in raw.columns
        assert col in enriched.columns

    assert math.isclose(enriched.loc[0, "temp_diff"], 10.5, rel_tol=1e-6)
    expected_power = 42.8 * 1551 * (2 * math.pi / 60)
    assert math.isclose(enriched.loc[0, "power_W"], expected_power, rel_tol=1e-6)
    assert math.isclose(enriched.loc[0, "wear_x_torque"], 428.0, rel_tol=1e-6)


def test_health_endpoint(client: TestClient) -> None:
    resp = client.get("/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ok"
    assert isinstance(body["model_name"], str) and body["model_name"]
    assert 0.0 <= body["default_threshold"] <= 1.0


def test_predict_valid_payload(client: TestClient) -> None:
    payload = {
        "type": "M",
        "air_temp_k": 298.1,
        "process_temp_k": 308.6,
        "rotational_speed_rpm": 1551,
        "torque_nm": 42.8,
        "tool_wear_min": 0,
    }
    resp = client.post("/predict", json=payload)
    assert resp.status_code == 200
    body = resp.json()
    assert 0.0 <= body["failure_probability"] <= 1.0
    assert body["prediction"] in (0, 1)
    assert body["label"] in ("Normal", "Failure Alert")
    assert 0.0 <= body["threshold_used"] <= 1.0
    assert isinstance(body["model_name"], str) and body["model_name"]


def test_predict_invalid_type_returns_422(client: TestClient) -> None:
    payload = {
        "type": "X",
        "air_temp_k": 298.1,
        "process_temp_k": 308.6,
        "rotational_speed_rpm": 1551,
        "torque_nm": 42.8,
        "tool_wear_min": 0,
    }
    resp = client.post("/predict", json=payload)
    assert resp.status_code == 422
