"""Evaluate leakage-safe 24-hour forecasting baselines."""

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

OUTPUT = ROOT / "reports/metrics"
OUTPUT.mkdir(parents=True, exist_ok=True)

df = pd.read_parquet(
    ROOT / "data/processed/hourly_traffic.parquet"
)

df = df.sort_values(
    ["id_institution", "timestamp"]
).reset_index(drop=True)

TARGET = "throughput_gbps"
HORIZON = 24

frames = []

for institution, group in df.groupby("id_institution"):

    group = group.sort_values("timestamp").copy()

    group["daily_naive"] = group[TARGET].shift(24)
    group["weekly_naive"] = group[TARGET].shift(168)

    for split in ["validation"]:

        positions = np.flatnonzero(
            group["split"].to_numpy() == split
        )

        for start in range(0, len(positions), HORIZON):

            block = positions[start:start + HORIZON]

            if len(block) != HORIZON:
                continue

            first = block[0]

            if first == 0:
                continue

            window = group.iloc[block].copy()

            origin = group.iloc[first - 1]

            window["forecast_origin"] = origin["timestamp"]
            window["horizon"] = np.arange(1, HORIZON + 1)
            window["persistence"] = origin[TARGET]

            frames.append(window[[
                "timestamp",
                "id_institution",
                "split",
                "forecast_origin",
                "horizon",
                TARGET,
                "persistence",
                "daily_naive",
                "weekly_naive"
            ]])

predictions = pd.concat(frames, ignore_index=True)

models = [
    "persistence",
    "daily_naive",
    "weekly_naive"
]

# Compare all models on identical observed rows.
common = predictions.dropna(
    subset=[TARGET] + models
).copy()

def metrics(actual, predicted):

    error = actual - predicted

    return {
        "mae_mbps": np.mean(np.abs(error)) * 1000,
        "rmse_mbps": np.sqrt(np.mean(error**2)) * 1000,
        "wape_pct": (
            np.sum(np.abs(error))
            / np.sum(np.abs(actual)) * 100
        )
    }

results = []
site_results = []

for model in models:

    valid = predictions.dropna(
        subset=[TARGET, model]
    )

    results.append({
        "model": model,
        "split": "validation",
        "evaluated_rows": len(common),
        "available_rows": len(valid),
        **metrics(common[TARGET], common[model])
    })

    for institution, group in common.groupby(
        "id_institution"
    ):
        site_results.append({
            "model": model,
            "id_institution": institution,
            "evaluated_rows": len(group),
            **metrics(group[TARGET], group[model])
        })

summary = pd.DataFrame(results).sort_values(
    "wape_pct"
)

by_site = pd.DataFrame(site_results)

summary.to_csv(
    OUTPUT / "baseline_metrics.csv",
    index=False
)

by_site.to_csv(
    OUTPUT / "baseline_by_institution.csv",
    index=False
)

predictions.to_parquet(
    ROOT / "data/processed/baseline_predictions.parquet",
    index=False
)

print("=== BASELINE VALIDATION RESULTS ===")
print(summary.to_string(index=False))

print("\n=== WAPE BY INSTITUTION (%) ===")
print(
    by_site.pivot(
        index="id_institution",
        columns="model",
        values="wape_pct"
    ).round(2)
)

print("\n=== EVALUATION COVERAGE ===")
print("Forecast rows:", len(predictions))
print("Observed targets:", predictions[TARGET].notna().sum())
print("Common evaluation rows:", len(common))
print("Best baseline:", summary.iloc[0]["model"])
