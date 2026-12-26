"""Integration tests for the CoreCapacity AI REST API."""

import pytest

from fastapi.testclient import TestClient

from api.main import app


@pytest.fixture(scope="module")
def client():

    with TestClient(app) as test_client:
        yield test_client


@pytest.fixture
def payload():

    return {
        "id_institution": 2,
        "forecast_origin": "2026-02-01T11:00:00Z",
        "capacity_mbps": 250,
        "planning_quantile": "p90"
    }


def test_home(client):

    response = client.get("/")

    assert response.status_code == 200
    assert response.json()["application"] == "CoreCapacity AI"


def test_health(client):

    response = client.get("/health")

    assert response.status_code == 200

    data = response.json()

    assert data["status"] == "healthy"
    assert data["model_loaded"] is True
    assert data["institutions"] == 10
    assert data["forecast_horizon_hours"] == 24


def test_institutions(client):

    response = client.get("/institutions")

    assert response.status_code == 200

    data = response.json()

    assert data["count"] == 10

    assert [
        row["id_institution"]
        for row in data["institutions"]
    ] == [0, 1, 2, 3, 48, 49, 50, 53, 57, 61]


def test_model_metadata(client):

    response = client.get("/model")

    assert response.status_code == 200

    data = response.json()

    assert data["model_name"] == "xgboost_log_tuned"
    assert data["feature_count"] == 36
    assert data["prediction_unit"] == "Mbps"
    assert data["default_quantile"] == "p90"


def test_forecast(client, payload):

    response = client.post("/forecast", json=payload)

    assert response.status_code == 200

    data = response.json()

    assert len(data["forecast"]) == 24

    assert [
        row["horizon"] for row in data["forecast"]
    ] == list(range(1, 25))

    assert data["summary"]["overall_status"] == "warning"

    assert data["summary"][
        "peak_planning_utilization_pct"
    ] == pytest.approx(81.60427, abs=0.01)

    assert data["summary"][
        "recommended_capacity_mbps"
    ] == 292

    assert data["summary"][
        "additional_capacity_mbps"
    ] == 42


@pytest.mark.parametrize(
    "quantile",
    ["p80", "p90", "p95"]
)
def test_planning_quantiles(client, payload, quantile):

    payload["planning_quantile"] = quantile

    response = client.post("/forecast", json=payload)

    assert response.status_code == 200

    data = response.json()

    assert data["planning_quantile"] == quantile

    for row in data["forecast"]:

        assert row["planning_forecast_mbps"] >= (
            row["point_forecast_mbps"]
        )


def test_quantile_ordering(client, payload):

    peaks = []

    for quantile in ["p80", "p90", "p95"]:

        payload["planning_quantile"] = quantile

        response = client.post("/forecast", json=payload)

        assert response.status_code == 200

        peaks.append(
            response.json()["summary"][
                "peak_planning_forecast_mbps"
            ]
        )

    assert peaks[0] < peaks[1] < peaks[2]


@pytest.mark.parametrize(
    "capacity,status",
    [
        (150, "critical"),
        (250, "warning"),
        (400, "normal")
    ]
)
def test_capacity_scenarios(
    client, payload, capacity, status
):

    payload["capacity_mbps"] = capacity

    response = client.post("/forecast", json=payload)

    assert response.status_code == 200

    assert response.json()["summary"][
        "overall_status"
    ] == status


@pytest.mark.parametrize(
    "capacity",
    [0, -100]
)
def test_invalid_capacity(client, payload, capacity):

    payload["capacity_mbps"] = capacity

    response = client.post("/forecast", json=payload)

    assert response.status_code == 422


def test_invalid_institution(client, payload):

    payload["id_institution"] = 999

    response = client.post("/forecast", json=payload)

    assert response.status_code == 400


def test_invalid_quantile(client, payload):

    payload["planning_quantile"] = "p99"

    response = client.post("/forecast", json=payload)

    assert response.status_code == 422


def test_invalid_origin(client, payload):

    payload["forecast_origin"] = "2027-01-01T00:00:00Z"

    response = client.post("/forecast", json=payload)

    assert response.status_code == 400


def test_unaligned_origin(client, payload):

    payload["forecast_origin"] = "2026-02-01T11:30:00Z"

    response = client.post("/forecast", json=payload)

    assert response.status_code == 400


def test_missing_timezone(client, payload):

    payload["forecast_origin"] = "2026-02-01T11:00:00"

    response = client.post("/forecast", json=payload)

    assert response.status_code == 422


def test_missing_required_field(client, payload):

    del payload["capacity_mbps"]

    response = client.post("/forecast", json=payload)

    assert response.status_code == 422


def test_openapi_schema(client):

    response = client.get("/openapi.json")

    assert response.status_code == 200

    paths = response.json()["paths"]

    assert "/forecast" in paths
    assert "/health" in paths


def test_swagger_documentation(client):

    response = client.get("/docs")

    assert response.status_code == 200
