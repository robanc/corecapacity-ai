"""Leakage-safe inference engine for CoreCapacity AI."""

from pathlib import Path
import json

import joblib
import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]

with (ROOT / "config/config.yaml").open() as f:
    CFG = yaml.safe_load(f)

TARGET = CFG["dataset"]["target"]
HORIZON = CFG["forecast"]["horizon_hours"]
LAGS = CFG["forecast"]["lags"]
WINDOWS = CFG["forecast"]["rolling_windows"]

ORIGIN_LAGS = [1, 6, 12, 24, 48, 168]

MIN_HISTORY = max(
    max(LAGS),
    max(ORIGIN_LAGS) + 1,
    max(WINDOWS)
)

assert min(LAGS) >= HORIZON


class ForecastEngine:
    """Generate 24-hour network throughput forecasts."""

    def __init__(self, root=ROOT):

        self.root = Path(root)

        self.artifact = joblib.load(
            self.root / "models/tuned_best_model.joblib"
        )

        self.model = self.artifact["model"]
        self.model_name = self.artifact["model_name"]
        self.features = self.artifact["feature_columns"]

        with (
            self.root / "models/calibration.json"
        ).open() as f:
            self.calibration = json.load(f)

        self.margins = self.calibration[
            "institution_margins_mbps"
        ]

        self.history = pd.read_parquet(
            self.root / "data/processed/hourly_traffic.parquet",
            columns=[
                "timestamp",
                "id_institution",
                TARGET,
                "n_packets",
                "n_flows"
            ]
        )

        self.history["timestamp"] = pd.to_datetime(
            self.history["timestamp"],
            utc=True
        )

        self.groups = {
            int(institution): group.sort_values(
                "timestamp"
            ).set_index("timestamp")
            for institution, group in
            self.history.groupby("id_institution")
        }

        assert len(self.features) == 36
        assert self.artifact["target_transform"] == "log"
        assert self.artifact["training_target_unit"] == "Mbps"

        assert set(self.groups) == {
            int(key) for key in self.margins
        }

        for group in self.groups.values():

            assert group.index.is_unique

            assert group.index.to_series().diff().dropna().eq(
                pd.Timedelta(hours=1)
            ).all()

    def institutions(self):

        return sorted(self.groups)

    def available_range(self, institution):

        if institution not in self.groups:
            raise ValueError("Unknown institution")

        group = self.groups[institution]

        return {
            "id_institution": institution,
            "earliest_origin": group.index[MIN_HISTORY - 1],
            "latest_origin": group.index[-1],
            "history_rows": len(group),
            "observed_rows": int(group[TARGET].count())
        }

    @staticmethod
    def normalize_origin(forecast_origin):

        origin = pd.Timestamp(forecast_origin)

        if pd.isna(origin):
            raise ValueError("Invalid forecast origin")

        if origin.tzinfo is None:
            raise ValueError(
                "Forecast origin must include a timezone"
            )

        origin = origin.tz_convert("UTC")

        if origin != origin.floor("h"):
            raise ValueError(
                "Forecast origin must align to an hourly timestamp"
            )

        return origin

    def build_features(self, institution, forecast_origin):

        if institution not in self.groups:
            raise ValueError("Unknown institution")

        origin = self.normalize_origin(forecast_origin)

        group = self.groups[institution]

        bounds = self.available_range(institution)

        if not (
            bounds["earliest_origin"]
            <= origin
            <= bounds["latest_origin"]
        ):
            raise ValueError(
                "Forecast origin outside supported historical range"
            )

        # Never access observations after the forecast origin.
        history = group.loc[:origin].tail(MIN_HISTORY).copy()

        if len(history) != MIN_HISTORY:
            raise ValueError("Insufficient historical slots")

        y = history[TARGET].astype("float64")

        future = pd.date_range(
            start=origin + pd.Timedelta(hours=1),
            periods=HORIZON,
            freq="h"
        )

        f = pd.DataFrame({
            "timestamp": future,
            "id_institution": institution,
            "forecast_origin": origin,
            "horizon": np.arange(1, HORIZON + 1)
        })

        # Target-relative historical traffic lags.
        for lag in LAGS:

            lookup = future - pd.Timedelta(hours=lag)

            assert (lookup <= origin).all()

            f[f"lag_{lag}"] = y.reindex(
                lookup
            ).to_numpy()

        # Calendar features for each predicted hour.
        local = f["timestamp"].dt.tz_convert(
            "Europe/Prague"
        )

        f["hour"] = local.dt.hour
        f["day_of_week"] = local.dt.day_of_week
        f["month"] = local.dt.month

        f["is_weekend"] = (
            f["day_of_week"] >= 5
        ).astype(int)

        f["hour_sin"] = np.sin(
            2 * np.pi * f["hour"] / 24
        )

        f["hour_cos"] = np.cos(
            2 * np.pi * f["hour"] / 24
        )

        f["dow_sin"] = np.sin(
            2 * np.pi * f["day_of_week"] / 7
        )

        f["dow_cos"] = np.cos(
            2 * np.pi * f["day_of_week"] / 7
        )

        # Origin features remain constant across the horizon.
        f["origin_traffic"] = y.iloc[-1]

        f["origin_packets"] = np.log1p(
            float(history["n_packets"].iloc[-1])
        )

        f["origin_flows"] = np.log1p(
            float(history["n_flows"].iloc[-1])
        )

        for lag in ORIGIN_LAGS:

            f[f"origin_lag_{lag}"] = y.iloc[-1 - lag]

        # Match the training rolling-window definitions.
        for window in WINDOWS:

            rolling = y.rolling(
                window,
                min_periods=int(window * 0.75)
            )

            f[f"rolling_mean_{window}"] = (
                rolling.mean().iloc[-1]
            )

            f[f"rolling_std_{window}"] = (
                rolling.std().iloc[-1]
            )

            f[f"rolling_max_{window}"] = (
                rolling.max().iloc[-1]
            )

            f[f"coverage_{window}"] = (
                y.notna().rolling(window).mean().iloc[-1]
            )

        metadata = ["timestamp", "forecast_origin"]

        return f[metadata + self.features]

    def forecast(
        self,
        institution,
        forecast_origin,
        quantile="p90"
    ):

        if quantile not in ["p80", "p90", "p95"]:
            raise ValueError("Unsupported planning quantile")

        features = self.build_features(
            institution,
            forecast_origin
        )

        raw = self.model.predict(
            features[self.features]
        )

        # Reverse log1p transformation to obtain Mbps.
        point_mbps = np.maximum(
            np.expm1(raw.astype("float64")),
            0
        )

        if not np.isfinite(point_mbps).all():
            raise RuntimeError("Non-finite model predictions")

        margin = float(
            self.margins[str(institution)][quantile]
        )

        result = features[[
            "timestamp",
            "forecast_origin",
            "id_institution",
            "horizon"
        ]].copy()

        result["point_forecast_mbps"] = point_mbps

        result["safety_margin_mbps"] = margin

        result["planning_forecast_mbps"] = (
            point_mbps + margin
        )

        result["planning_quantile"] = quantile

        result["history_coverage_24_pct"] = (
            features["coverage_24"] * 100
        )

        result["history_coverage_168_pct"] = (
            features["coverage_168"] * 100
        )

        return result
