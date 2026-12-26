"""Regression tests for retrospective forecast evaluation."""

import numpy as np
import pytest

from fastapi.testclient import TestClient

from api.main import app
from src.inference import ForecastEngine
from src.historical_comparison import compare_history


@pytest.fixture(scope="module")
def engine():
    return ForecastEngine()


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as test_client:
        yield test_client


@pytest.fixture(scope="module")
def historical_result(engine):
    return compare_history(
        engine=engine,
        institution=2,
        forecast_origin="2026-02-01T11:00:00Z",
        capacity_mbps=250,
        quantile="p90"
    )


def test_historical_comparison(historical_result):
    assert historical_result["evaluation_type"] == "retrospective"
    assert historical_result["id_institution"] == 2
    assert len(historical_result["comparison"]) == 24


def test_complete_observations(historical_result):
    metrics = historical_result["metrics"]

    assert metrics["forecast_hours"] == 24
    assert metrics["observed_hours"] == 24
    assert metrics["missing_hours"] == 0
    assert metrics["observation_coverage_pct"] == 100.0


def test_accuracy_metrics(historical_result):
    metrics = historical_result["metrics"]

    assert metrics["mae_mbps"] == pytest.approx(
        17.9887708358, abs=0.01
    )
    assert metrics["rmse_mbps"] == pytest.approx(
        19.1887555183, abs=0.01
    )
    assert metrics["wape_pct"] == pytest.approx(
        41.9466375735, abs=0.01
    )


def test_error_calculation(historical_result):
    for row in historical_result["comparison"]:
        if row["is_observed"]:
            expected = (
                row["point_forecast_mbps"]
                - row["actual_mbps"]
            )

            assert row["error_mbps"] == pytest.approx(
                expected, abs=1e-6
            )

            assert row["absolute_error_mbps"] == pytest.approx(
                abs(expected), abs=1e-6
            )


def test_planning_coverage(historical_result):
    metrics = historical_result["metrics"]

    assert metrics["planning_coverage_pct"] == 100.0
    assert metrics["actual_over_capacity_hours"] == 0


def test_missing_actual_observations(engine):
    result = compare_history(
        engine=engine,
        institution=2,
        forecast_origin="2026-06-30T21:00:00Z",
        capacity_mbps=250,
        quantile="p90"
    )

    metrics = result["metrics"]

    assert len(result["comparison"]) == 24
    assert metrics["observed_hours"] == 0
    assert metrics["missing_hours"] == 24
    assert metrics["observation_coverage_pct"] == 0.0

    for name in [
        "mae_mbps",
        "rmse_mbps",
        "wape_pct",
        "bias_pct",
        "planning_coverage_pct",
        "actual_peak_mbps",
        "actual_peak_utilization_pct",
        "actual_over_capacity_hours"
    ]:
        assert metrics[name] is None

    for row in result["comparison"]:
        assert not row["is_observed"]
        assert row["actual_mbps"] is None
        assert np.isfinite(row["point_forecast_mbps"])


def test_historical_comparison_api(client):
    response = client.post(
        "/historical-comparison",
        json={
            "id_institution": 2,
            "forecast_origin": "2026-02-01T11:00:00Z",
            "capacity_mbps": 250,
            "planning_quantile": "p90"
        }
    )

    assert response.status_code == 200
    result = response.json()

    assert result["metrics"]["observed_hours"] == 24
    assert len(result["comparison"]) == 24


def test_historical_api_missing_observations(client):
    response = client.post(
        "/historical-comparison",
        json={
            "id_institution": 2,
            "forecast_origin": "2026-06-30T21:00:00Z",
            "capacity_mbps": 250,
            "planning_quantile": "p90"
        }
    )

    assert response.status_code == 200
    assert response.json()["metrics"]["observed_hours"] == 0
    assert response.json()["metrics"]["mae_mbps"] is None


@pytest.mark.parametrize("capacity", [0, -100])
def test_invalid_capacity(client, capacity):
    response = client.post(
        "/historical-comparison",
        json={
            "id_institution": 2,
            "forecast_origin": "2026-02-01T11:00:00Z",
            "capacity_mbps": capacity,
            "planning_quantile": "p90"
        }
    )

    assert response.status_code == 422
