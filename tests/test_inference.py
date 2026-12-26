"""Validate training-serving feature and prediction consistency."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.inference import ForecastEngine

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def engine():
    return ForecastEngine()


@pytest.fixture(scope="module")
def reference():

    df = pd.read_parquet(
        ROOT / "data/processed/forecast_features.parquet"
    )

    return df[df["split"] == "test"].copy()


@pytest.fixture(scope="module")
def predictions():

    return pd.read_parquet(
        ROOT / "data/processed/test_predictions.parquet"
    )


def test_supported_institutions(engine):

    assert engine.institutions() == [
        0, 1, 2, 3, 48, 49, 50, 53, 57, 61
    ]


@pytest.mark.parametrize(
    "institution",
    [0, 1, 2, 3, 48, 49, 50, 53, 57, 61]
)
def test_feature_consistency(
    engine,
    reference,
    institution
):

    site = reference[
        reference["id_institution"] == institution
    ]

    origins = sorted(site["forecast_origin"].unique())

    # Beginning, middle and end of the test period.
    for origin in [
        origins[0],
        origins[len(origins) // 2],
        origins[-1]
    ]:

        expected = site[
            site["forecast_origin"] == origin
        ].sort_values("horizon")

        actual = engine.build_features(
            institution,
            origin
        )

        assert len(actual) == 24

        assert actual["timestamp"].tolist() == (
            expected["timestamp"].tolist()
        )

        np.testing.assert_allclose(
            actual[engine.features].to_numpy(
                dtype="float64"
            ),
            expected[engine.features].to_numpy(
                dtype="float64"
            ),
            rtol=1e-6,
            atol=1e-8,
            equal_nan=True
        )


@pytest.mark.parametrize(
    "institution",
    [0, 2, 49, 61]
)
def test_prediction_consistency(
    engine,
    predictions,
    institution
):

    site = predictions[
        predictions["id_institution"] == institution
    ]

    origins = sorted(site["forecast_origin"].unique())

    for origin in [
        origins[0],
        origins[len(origins) // 2],
        origins[-1]
    ]:

        expected = site[
            site["forecast_origin"] == origin
        ].sort_values("horizon")

        actual = engine.forecast(
            institution,
            origin,
            quantile="p90"
        )

        np.testing.assert_allclose(
            actual["point_forecast_mbps"],
            expected["tuned_xgboost"],
            rtol=1e-5,
            atol=1e-4
        )

        np.testing.assert_allclose(
            actual["planning_forecast_mbps"],
            expected["planning_p90"],
            rtol=1e-5,
            atol=1e-4
        )


def test_invalid_institution(engine):

    with pytest.raises(ValueError):
        engine.forecast(
            999,
            "2026-02-01T11:00:00Z"
        )


def test_invalid_quantile(engine):

    with pytest.raises(ValueError):
        engine.forecast(
            2,
            "2026-02-01T11:00:00Z",
            quantile="p99"
        )


def test_invalid_origin(engine):

    with pytest.raises(ValueError):
        engine.forecast(
            2,
            "2027-01-01T00:00:00Z"
        )


def test_timezone_required(engine):

    with pytest.raises(ValueError):
        engine.forecast(
            2,
            "2026-02-01T11:00:00"
        )


def test_hour_alignment(engine):

    with pytest.raises(ValueError):
        engine.forecast(
            2,
            "2026-02-01T11:30:00Z"
        )


def test_future_forecast(engine):

    latest = engine.available_range(2)["latest_origin"]

    result = engine.forecast(2, latest)

    assert len(result) == 24

    assert result["timestamp"].min() > latest

    assert np.isfinite(
        result["point_forecast_mbps"]
    ).all()


def test_no_future_leakage(engine):

    origin = pd.Timestamp("2026-02-01T11:00:00Z")

    original = engine.build_features(2, origin)

    group = engine.groups[2]

    try:

        engine.groups[2] = group.loc[:origin].copy()

        truncated = engine.build_features(2, origin)

        pd.testing.assert_frame_equal(
            original,
            truncated
        )

    finally:

        engine.groups[2] = group
