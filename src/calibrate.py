"""Calibrate conservative network capacity planning forecasts."""

from pathlib import Path
import json

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

METRIC_DIR = ROOT / "reports/metrics"
DATA_DIR = ROOT / "data/processed"
MODEL_DIR = ROOT / "models"

df = pd.read_parquet(
    DATA_DIR / "tuned_predictions.parquet"
)

df = df.dropna(subset=[
    "throughput_gbps",
    "selected_xgboost"
]).copy()

df["actual_mbps"] = (
    df["throughput_gbps"] * 1000
)

df["forecast_mbps"] = (
    df["selected_xgboost"] * 1000
)

df["residual_mbps"] = (
    df["actual_mbps"] - df["forecast_mbps"]
)

QUANTILES = [0.80, 0.90, 0.95]

calibration = {}
results = []

print("=== CALIBRATION DATA ===")
print("Validation rows:", len(df))
print("Institutions:", df["id_institution"].nunique())

for institution, group in df.groupby("id_institution"):

    calibration[str(int(institution))] = {}

    for q in QUANTILES:

        adjustment = max(
            0.0,
            float(group["residual_mbps"].quantile(q))
        )

        calibration[str(int(institution))][
            f"p{int(q * 100)}"
        ] = adjustment

        upper = group["forecast_mbps"] + adjustment

        coverage = (
            group["actual_mbps"] <= upper
        ).mean() * 100

        results.append({
            "id_institution": int(institution),
            "quantile": q,
            "calibration_rows": len(group),
            "margin_mbps": adjustment,
            "calibration_coverage_pct": float(coverage),
            "mean_forecast_mbps": float(
                group["forecast_mbps"].mean()
            ),
            "mean_planning_mbps": float(upper.mean())
        })

summary = pd.DataFrame(results)

summary.to_csv(
    METRIC_DIR / "calibration_by_institution.csv",
    index=False
)

for q in QUANTILES:

    name = f"p{int(q * 100)}"

    margins = df["id_institution"].map(
        lambda x: calibration[str(int(x))][name]
    )

    df[f"planning_{name}_mbps"] = (
        df["forecast_mbps"] + margins
    )

overall = []

for name in [
    "forecast_mbps",
    "planning_p80_mbps",
    "planning_p90_mbps",
    "planning_p95_mbps"
]:

    actual = df["actual_mbps"].to_numpy()
    predicted = df[name].to_numpy()

    error = predicted - actual

    overall.append({
        "forecast": name,
        "coverage_pct": float(
            np.mean(predicted >= actual) * 100
        ),
        "underprediction_pct": float(
            np.mean(predicted < actual) * 100
        ),
        "bias_pct": float(
            error.sum() / actual.sum() * 100
        ),
        "wape_pct": float(
            np.abs(error).sum()
            / actual.sum() * 100
        ),
        "mean_mbps": float(predicted.mean())
    })

overall = pd.DataFrame(overall)

overall.to_csv(
    METRIC_DIR / "calibration_comparison.csv",
    index=False
)

metadata = {
    "method": "institution_residual_quantiles",
    "calibration_split": "validation",
    "residual_unit": "Mbps",
    "default_quantile": "p90",
    "calibration_rows": len(df),
    "institution_margins_mbps": calibration
}

with (MODEL_DIR / "calibration.json").open("w") as f:
    json.dump(metadata, f, indent=2)

with (METRIC_DIR / "calibration_metadata.json").open("w") as f:
    json.dump(metadata, f, indent=2)

df.to_parquet(
    DATA_DIR / "calibrated_predictions.parquet",
    index=False
)

print("\n=== INSTITUTION CALIBRATION ===")
print(summary.round(3).to_string(index=False))

print("\n=== FORECAST COMPARISON ===")
print(overall.round(3).to_string(index=False))

print("\n=== P90 SAFETY MARGINS ===")

print(
    summary[summary["quantile"] == 0.90][[
        "id_institution",
        "margin_mbps",
        "calibration_coverage_pct"
    ]].round(3).to_string(index=False)
)

print("\nCalibration completed successfully.")
