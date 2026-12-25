"""Tune XGBoost using chronological validation data."""

from pathlib import Path
from itertools import product
import time
import json

import joblib
import numpy as np
import pandas as pd

from sklearn.base import clone

ROOT = Path(__file__).resolve().parents[1]

MODEL_DIR = ROOT / "models"
METRIC_DIR = ROOT / "reports/metrics"

TARGET = "throughput_gbps"

artifact = joblib.load(
    MODEL_DIR / "initial_best_model.joblib"
)

FEATURES = artifact["feature_columns"]

df = pd.read_parquet(
    ROOT / "data/processed/forecast_features.parquet"
)

baseline = pd.read_parquet(
    ROOT / "data/processed/baseline_predictions.parquet"
)

keys = [
    "id_institution",
    "timestamp",
    "forecast_origin",
    "horizon"
]

baseline_cols = [
    "persistence",
    "daily_naive",
    "weekly_naive"
]

train = df[
    df["split"] == "train"
].dropna(subset=[TARGET]).copy()

validation = df[
    df["split"] == "validation"
].merge(
    baseline[keys + baseline_cols],
    on=keys,
    validate="one_to_one"
)

common = validation.dropna(
    subset=[TARGET] + baseline_cols
).copy()

assert len(common) == 35160

X_train = train[FEATURES]
y_train = train[TARGET].to_numpy() * 1000

X_val = common[FEATURES]
y_val = common[TARGET].to_numpy() * 1000

# Define high traffic using training-only P95.
thresholds = train.groupby(
    "id_institution"
)[TARGET].quantile(0.95) * 1000

high_threshold = common["id_institution"].map(
    thresholds
).to_numpy()

high_mask = y_val >= high_threshold


def metrics(actual, predicted):

    error = predicted - actual

    return {
        "mae_mbps": float(np.mean(np.abs(error))),
        "rmse_mbps": float(
            np.sqrt(np.mean(error**2))
        ),
        "wape_pct": float(
            np.abs(error).sum()
            / np.abs(actual).sum() * 100
        ),
        "bias_pct": float(
            error.sum() / actual.sum() * 100
        ),
        "high_traffic_wape_pct": float(
            np.abs(error[high_mask]).sum()
            / actual[high_mask].sum() * 100
        ),
        "high_traffic_underprediction_pct": float(
            np.mean(error[high_mask] < 0) * 100
        ),
        "high_traffic_bias_pct": float(
            error[high_mask].sum()
            / actual[high_mask].sum() * 100
        )
    }


def predict_mbps(model, X):

    prediction = np.expm1(model.predict(X))

    prediction = np.maximum(prediction, 0)

    assert np.isfinite(prediction).all()

    return prediction


initial_model = artifact["model"]

initial_pred = predict_mbps(initial_model, X_val)

initial_metrics = metrics(y_val, initial_pred)

baseline_metrics = metrics(
    y_val,
    common["daily_naive"].to_numpy() * 1000
)

best_wape = initial_metrics["wape_pct"]
best_metrics = initial_metrics
best_params = None
best_model = initial_model
best_pred = initial_pred

results = [{
    "trial": 0,
    "configuration": "initial_model",
    **initial_metrics
}]

print("=== INITIAL MODEL ===")
print(json.dumps(initial_metrics, indent=2))

grid = list(product(
    [300, 600],
    [4, 6, 8],
    [0.03, 0.05],
    [1, 5]
))

print("\nTuning configurations:", len(grid))

for trial, values in enumerate(grid, start=1):

    trees, depth, lr, child = values

    params = {
        "n_estimators": trees,
        "max_depth": depth,
        "learning_rate": lr,
        "min_child_weight": child
    }

    model = clone(initial_model)

    model.set_params(**{
        f"model__{key}": value
        for key, value in params.items()
    })

    start = time.perf_counter()

    model.fit(
        X_train,
        np.log1p(y_train)
    )

    fit_seconds = time.perf_counter() - start

    pred = predict_mbps(model, X_val)

    result = metrics(y_val, pred)

    results.append({
        "trial": trial,
        "configuration": "tuned",
        **params,
        **result,
        "fit_seconds": fit_seconds
    })

    print(
        f"Trial {trial:02d}/{len(grid)} | "
        f"trees={trees} depth={depth} "
        f"lr={lr} child={child} | "
        f"WAPE={result['wape_pct']:.4f}% | "
        f"Time={fit_seconds:.2f}s",
        flush=True
    )

    if result["wape_pct"] < best_wape:

        best_wape = result["wape_pct"]
        best_metrics = result
        best_params = params
        best_model = model
        best_pred = pred

        print("  New best configuration!")

    pd.DataFrame(results).sort_values(
        "wape_pct"
    ).to_csv(
        METRIC_DIR / "tuning_results.csv",
        index=False
    )


final_artifact = dict(artifact)

final_artifact.update({
    "model": best_model,
    "model_name": (
        "xgboost_log_tuned"
        if best_params is not None
        else "xgboost_log"
    ),
    "validation_metrics": best_metrics,
    "tuned_parameters": best_params
})

joblib.dump(
    final_artifact,
    MODEL_DIR / "tuned_best_model.joblib",
    compress=3
)

comparison = pd.DataFrame([
    {"model": "daily_naive", **baseline_metrics},
    {"model": "initial_xgboost", **initial_metrics},
    {"model": "selected_xgboost", **best_metrics}
])

comparison.to_csv(
    METRIC_DIR / "tuned_model_comparison.csv",
    index=False
)

predictions = common[
    keys + [TARGET] + baseline_cols
].copy()

predictions["initial_xgboost"] = initial_pred / 1000
predictions["selected_xgboost"] = best_pred / 1000

predictions.to_parquet(
    ROOT / "data/processed/tuned_predictions.parquet",
    index=False
)

metadata = {
    "selected_model": final_artifact["model_name"],
    "best_parameters": best_params,
    "initial_metrics": initial_metrics,
    "selected_metrics": best_metrics,
    "baseline_metrics": baseline_metrics,
    "validation_rows": len(common),
    "tuning_trials": len(grid),
    "baseline_improvement_pct": float(
        100 * (
            1 - best_wape
            / baseline_metrics["wape_pct"]
        )
    )
}

with (METRIC_DIR / "tuning_metadata.json").open("w") as f:
    json.dump(metadata, f, indent=2)

print("\n=== TOP 10 CONFIGURATIONS ===")

print(
    pd.DataFrame(results)
    .sort_values("wape_pct")
    .head(10)
    .to_string(index=False)
)

print("\n=== FINAL COMPARISON ===")
print(comparison.to_string(index=False))

print("\n=== SELECTED CONFIGURATION ===")
print(json.dumps(metadata, indent=2))

print("\nHyperparameter tuning completed successfully.")
