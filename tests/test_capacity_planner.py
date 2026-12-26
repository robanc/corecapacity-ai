"""Unit tests for network capacity planning."""

import numpy as np
import pandas as pd
import pytest

from src.capacity_planner import (
    assess_capacity,
    summarize_capacity
)


@pytest.fixture
def forecast():

    return pd.DataFrame({
        "timestamp": pd.date_range(
            "2026-02-01T12:00:00Z",
            periods=4,
            freq="h"
        ),
        "point_forecast_mbps": [
            40.0, 60.0, 75.0, 100.0
        ],
        "planning_forecast_mbps": [
            50.0, 70.0, 85.0, 110.0
        ]
    })


def test_utilization(forecast):

    result = assess_capacity(forecast, 100)

    np.testing.assert_allclose(
        result["planning_utilization_pct"],
        [50, 70, 85, 110]
    )


def test_status_thresholds(forecast):

    result = assess_capacity(forecast, 100)

    assert result["capacity_status"].tolist() == [
        "normal",
        "warning",
        "critical",
        "critical"
    ]


def test_headroom(forecast):

    result = assess_capacity(forecast, 100)

    np.testing.assert_allclose(
        result["available_headroom_mbps"],
        [50, 30, 15, -10]
    )


def test_recommended_capacity(forecast):

    result = assess_capacity(forecast, 100)

    np.testing.assert_allclose(
        result["recommended_capacity_mbps"],
        [72, 100, 122, 158]
    )


def test_summary(forecast):

    result = summarize_capacity(forecast, 100)

    assert result["forecast_hours"] == 4
    assert result["normal_hours"] == 1
    assert result["warning_hours"] == 1
    assert result["critical_hours"] == 2
    assert result["over_capacity_hours"] == 1
    assert result["overall_status"] == "critical"
    assert result["recommended_capacity_mbps"] == 158
    assert result["additional_capacity_mbps"] == 58


def test_sufficient_capacity(forecast):

    result = summarize_capacity(forecast, 400)

    assert result["overall_status"] == "normal"
    assert result["additional_capacity_mbps"] == 0


@pytest.mark.parametrize(
    "capacity",
    [0, -100, float("nan"), float("inf")]
)
def test_invalid_capacity(forecast, capacity):

    with pytest.raises(ValueError):
        assess_capacity(forecast, capacity)


@pytest.mark.parametrize(
    "warning,critical",
    [(0, 0.85), (0.9, 0.8), (0.7, 1.1)]
)
def test_invalid_thresholds(
    forecast, warning, critical
):

    with pytest.raises(ValueError):

        assess_capacity(
            forecast,
            100,
            warning,
            critical
        )


def test_empty_forecast(forecast):

    with pytest.raises(ValueError):
        assess_capacity(forecast.iloc[:0], 100)


@pytest.mark.parametrize(
    "value",
    [-1, float("nan"), float("inf")]
)
def test_invalid_demand(forecast, value):

    forecast.loc[0, "planning_forecast_mbps"] = value

    with pytest.raises(ValueError):
        assess_capacity(forecast, 100)


def test_input_not_modified(forecast):

    original = forecast.copy(deep=True)

    assess_capacity(forecast, 100)

    pd.testing.assert_frame_equal(
        forecast,
        original
    )
