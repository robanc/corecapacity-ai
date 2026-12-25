"""Build leakage-safe features for 24-hour forecasts."""

from pathlib import Path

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

assert min(LAGS) >= HORIZON

df = pd.read_parquet(
    ROOT / "data/processed/hourly_traffic.parquet"
)

frames = []

for institution, group in df.groupby("id_institution"):

    g = group.sort_values("timestamp").reset_index(drop=True)

    y = g[TARGET].astype("float64")

    assert g["timestamp"].diff().dropna().eq(
        pd.Timedelta(hours=1)
    ).all()

    f = g[[
        "timestamp",
        "id_institution",
        "split",
        TARGET
    ]].copy()

    # Target-relative historical features.
    for lag in LAGS:
        f[f"lag_{lag}"] = y.shift(lag)

    # Features calculated at each possible origin.
    origin = pd.DataFrame({
        "origin_traffic": y,
        "origin_packets": np.log1p(
            g["n_packets"].astype("float64")
        ),
        "origin_flows": np.log1p(
            g["n_flows"].astype("float64")
        )
    })

    for lag in [1, 6, 12, 24, 48, 168]:
        origin[f"origin_lag_{lag}"] = y.shift(lag)

    for window in WINDOWS:

        rolling = y.rolling(
            window,
            min_periods=int(window * 0.75)
        )

        origin[f"rolling_mean_{window}"] = rolling.mean()
        origin[f"rolling_std_{window}"] = rolling.std()
        origin[f"rolling_max_{window}"] = rolling.max()

        origin[f"coverage_{window}"] = (
            y.notna().rolling(window).mean()
        )

    # Calendar features for the predicted hour.
    local = f["timestamp"].dt.tz_convert("Europe/Prague")

    f["hour"] = local.dt.hour
    f["day_of_week"] = local.dt.day_of_week
    f["month"] = local.dt.month
    f["is_weekend"] = (f["day_of_week"] >= 5).astype(int)

    f["hour_sin"] = np.sin(2 * np.pi * f["hour"] / 24)
    f["hour_cos"] = np.cos(2 * np.pi * f["hour"] / 24)

    f["dow_sin"] = np.sin(
        2 * np.pi * f["day_of_week"] / 7
    )

    f["dow_cos"] = np.cos(
        2 * np.pi * f["day_of_week"] / 7
    )

    # Same 24-hour forecast windows as the baselines.
    for split in ["train", "validation", "test"]:

        positions = np.flatnonzero(
            g["split"].to_numpy() == split
        )

        blocks = len(positions) // HORIZON

        if blocks == 0:
            continue

        positions = positions[:blocks * HORIZON]

        horizons = np.tile(
            np.arange(1, HORIZON + 1),
            blocks
        )

        origin_positions = positions - horizons

        valid = origin_positions >= max(LAGS) - 1

        positions = positions[valid]
        horizons = horizons[valid]
        origin_positions = origin_positions[valid]

        block = f.iloc[positions].reset_index(drop=True)

        block["horizon"] = horizons

        block["forecast_origin"] = (
            g.iloc[origin_positions]["timestamp"].array
        )

        historical = origin.iloc[
            origin_positions
        ].reset_index(drop=True)

        block = pd.concat(
            [block, historical],
            axis=1
        )

        frames.append(block)

    print(f"Prepared features for institution {institution}")

features = pd.concat(frames, ignore_index=True)

features = features.sort_values(
    ["id_institution", "timestamp"]
).reset_index(drop=True)

assert not features.duplicated(
    ["id_institution", "timestamp"]
).any()

assert (
    features["timestamp"] - features["forecast_origin"]
).eq(
    pd.to_timedelta(features["horizon"], unit="h")
).all()

for lag in LAGS:

    assert (
        features["timestamp"] - pd.Timedelta(hours=lag)
        <= features["forecast_origin"]
    ).all()

# Preserve missing features for model-specific handling.
# Missing targets cannot be used for supervised learning.

output = ROOT / "data/processed/forecast_features.parquet"

features.to_parquet(output, index=False)

print("\n=== FEATURE DATASET ===")
print("Shape:", features.shape)
print("Institutions:", features["id_institution"].nunique())

print("\n=== SPLIT COUNTS ===")
print(features.groupby("split").agg(
    rows=(TARGET, "size"),
    observed_targets=(TARGET, "count")
))

print("\n=== FEATURE COLUMNS ===")
print(features.columns.tolist())

print("\n=== MISSING VALUES ===")
print(features.isna().sum())

print("\n=== LEAKAGE CHECKS ===")
print("All temporal assertions passed.")

print("\nSaved:", output)
print("Size MiB:", round(output.stat().st_size / 1024**2, 2))
