"""Evaluate frozen forecasting models on held-out test data."""

from pathlib import Path
import json

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

DATA = ROOT / "data/processed"
MODELS = ROOT / "models"
REPORTS = ROOT / "reports/metrics"

TARGET = "throughput_gbps"

df = pd.read_parquet(
    DATA / "forecast_features.parquet"
)

initial = joblib.load(
    MODELS / "initial_best_model.joblib"
)

selected = joblib.load(
    MODELS / "tuned_best_model.joblib"
)

with (MODELS / "calibration.json").open() as f:
    calibration = json.load(f)

margins = calibration["institution_margins_mbps"]

train = df[df["split"] == "train"].copy()

test = df[df["split"] == "test"].copy()

print("=== TEST DATASET ===")
print("Rows:", len(test))
print("Institutions:", test["id_institution"].nunique())
print("Start:", test["timestamp"].min())
print("End:", test["timestamp"].max())
print("Missing targets:", test[TARGET].isna().sum())

# Training-only high-traffic thresholds.
thresholds = train.groupby(
    "id_institution"
)[TARGET].quantile(0.95) * 1000

test["actual_mbps"] = test[TARGET] * 1000

test["high_threshold_mbps"] = (
    test["id_institution"].map(thresholds)
)

test["persistence"] = (
    test["origin_traffic"] * 1000
)

test["daily_naive"] = test["lag_24"] * 1000
test["weekly_naive"] = test["lag_168"] * 1000


def predict(artifact, frame):

    features = artifact["feature_columns"]

    pred = artifact["model"].predict(
        frame[features]
    )

    pred = np.maximum(np.expm1(pred), 0)

    assert np.isfinite(pred).all()

    return pred


test["initial_xgboost"] = predict(initial, test)

test["tuned_xgboost"] = predict(selected, test)

for q in ["p80", "p90", "p95"]:

    adjustment = test["id_institution"].map(
        lambda x: margins[str(int(x))][q]
    )

    test[f"planning_{q}"] = (
        test["tuned_xgboost"] + adjustment
    )


POINT_MODELS = [
    "persistence",
    "daily_naive",
    "weekly_naive",
    "initial_xgboost",
    "tuned_xgboost"
]

PLANNING_MODELS = [
    "planning_p80",
    "planning_p90",
    "planning_p95"
]

ALL_MODELS = POINT_MODELS + PLANNING_MODELS

observed = test.dropna(
    subset=["actual_mbps"]
).copy()

common = observed.dropna(
    subset=ALL_MODELS
).copy()

print("\n=== EVALUATION AVAILABILITY ===")
print("Total test rows:", len(test))
print("Observed targets:", len(observed))
print("Common evaluation rows:", len(common))
print(
    "Common evaluation coverage:",
    round(len(common) / len(test) * 100, 3),
    "%"
)


def evaluate(frame, model):

    actual = frame["actual_mbps"].to_numpy()

    pred = frame[model].to_numpy()

    error = pred - actual

    high = actual >= frame[
        "high_threshold_mbps"
    ].to_numpy()

    denominator = np.abs(actual).sum()

    return {
        "rows": len(frame),
        "mae_mbps": float(np.mean(np.abs(error))),
        "rmse_mbps": float(np.sqrt(np.mean(error**2))),
        "wape_pct": float(
            np.abs(error).sum() / denominator * 100
        ) if denominator > 0 else np.nan,
        "bias_pct": float(
            error.sum() / denominator * 100
        ) if denominator > 0 else np.nan,
        "coverage_pct": float(
            np.mean(pred >= actual) * 100
        ),
        "underprediction_pct": float(
            np.mean(pred < actual) * 100
        ),
        "high_traffic_rows": int(high.sum()),
        "high_traffic_wape_pct": float(
            np.abs(error[high]).sum()
            / actual[high].sum() * 100
        ) if high.any() else np.nan,
        "high_traffic_underprediction_pct": float(
            np.mean(error[high] < 0) * 100
        ) if high.any() else np.nan,
        "high_traffic_bias_pct": float(
            error[high].sum()
            / actual[high].sum() * 100
        ) if high.any() else np.nan
    }


results = pd.DataFrame([
    {"model": name, **evaluate(common, name)}
    for name in ALL_MODELS
])

results.to_csv(
    REPORTS / "test_model_comparison.csv",
    index=False
)

# Also evaluate ML forecasts on all observed targets.
ml_results = pd.DataFrame([
    {"model": name, **evaluate(observed, name)}
    for name in [
        "initial_xgboost",
        "tuned_xgboost"
    ] + PLANNING_MODELS
])

ml_results.to_csv(
    REPORTS / "test_all_observed.csv",
    index=False
)

by_institution = []

for institution, group in common.groupby(
    "id_institution"
):

    for name in ALL_MODELS:

        by_institution.append({
            "id_institution": int(institution),
            "model": name,
            **evaluate(group, name)
        })

pd.DataFrame(by_institution).to_csv(
    REPORTS / "test_by_institution.csv",
    index=False
)

by_horizon = []

for horizon, group in common.groupby("horizon"):

    for name in ALL_MODELS:

        by_horizon.append({
            "horizon": int(horizon),
            "model": name,
            **evaluate(group, name)
        })

pd.DataFrame(by_horizon).to_csv(
    REPORTS / "test_by_horizon.csv",
    index=False
)

point_results = results[
    results["model"].isin(POINT_MODELS)
].sort_values("wape_pct")

baseline_wape = float(
    results.loc[
        results["model"] == "daily_naive",
        "wape_pct"
    ].iloc[0]
)

selected_wape = float(
    results.loc[
        results["model"] == "tuned_xgboost",
        "wape_pct"
    ].iloc[0]
)

p90_coverage = float(
    results.loc[
        results["model"] == "planning_p90",
        "coverage_pct"
    ].iloc[0]
)

metadata = {
    "selected_model": selected["model_name"],
    "selection_split": "validation",
    "evaluation_split": "test",
    "test_rows": len(test),
    "observed_targets": len(observed),
    "common_evaluation_rows": len(common),
    "missing_targets": int(test[TARGET].isna().sum()),
    "test_start": str(test["timestamp"].min()),
    "test_end": str(test["timestamp"].max()),
    "daily_naive_wape_pct": baseline_wape,
    "selected_model_wape_pct": selected_wape,
    "baseline_improvement_pct": float(
        (1 - selected_wape / baseline_wape) * 100
    ),
    "p90_test_coverage_pct": p90_coverage,
    "p90_coverage_target_pct": 90.0,
    "p90_coverage_gap_pp": p90_coverage - 90.0
}

with (REPORTS / "test_metadata.json").open("w") as f:
    json.dump(metadata, f, indent=2)

test[[
    "timestamp",
    "forecast_origin",
    "id_institution",
    "horizon",
    "actual_mbps",
    "high_threshold_mbps"
] + ALL_MODELS].to_parquet(
    DATA / "test_predictions.parquet",
    index=False
)

print("\n=== POINT FORECAST COMPARISON ===")

print(
    point_results.round(3).to_string(index=False)
)

print("\n=== PLANNING FORECAST COMPARISON ===")

print(
    results[
        results["model"].isin(PLANNING_MODELS)
    ].round(3).to_string(index=False)
)

print("\n=== ALL OBSERVED TEST TARGETS ===")

print(ml_results.round(3).to_string(index=False))

print("\n=== FINAL TEST METADATA ===")
print(json.dumps(metadata, indent=2))

print("\nHeld-out test evaluation completed successfully.")
