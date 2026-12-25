"""Train and compare CoreCapacity AI forecasting models."""

from pathlib import Path
import time
import json

import joblib
import numpy as np
import pandas as pd
import yaml

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from xgboost import XGBRegressor


ROOT = Path(__file__).resolve().parent

with (ROOT / "config/config.yaml").open() as f:
    CFG = yaml.safe_load(f)

SEED = CFG["training"]["random_state"]
N_JOBS = CFG["training"]["n_jobs"]
TARGET = CFG["dataset"]["target"]

MODEL_DIR = ROOT / "models"
METRIC_DIR = ROOT / "reports/metrics"

MODEL_DIR.mkdir(exist_ok=True)
METRIC_DIR.mkdir(parents=True, exist_ok=True)

df = pd.read_parquet(
    ROOT / "data/processed/forecast_features.parquet"
)

excluded = [
    "timestamp",
    "forecast_origin",
    "split",
    TARGET
]

FEATURES = [
    col for col in df.columns
    if col not in excluded
]

CATEGORICAL = ["id_institution"]

NUMERIC = [
    col for col in FEATURES
    if col not in CATEGORICAL
]

train = df[
    df["split"] == "train"
].dropna(subset=[TARGET]).copy()

validation = df[
    df["split"] == "validation"
].copy()

# Align evaluation with the baseline comparison.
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

validation = validation.merge(
    baseline[keys + baseline_cols],
    on=keys,
    how="inner",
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

print("=== TRAINING DATA ===")
print("Training rows:", len(X_train))
print("Validation rows:", len(X_val))
print("Predictor features:", len(FEATURES))
print("CPU workers:", N_JOBS)


def make_model(name):

    if name == "ridge":

        numeric = Pipeline([
            ("imputer", SimpleImputer(
                strategy="median",
                add_indicator=True
            )),
            ("scaler", StandardScaler())
        ])

        estimator = Ridge(alpha=10.0)

    elif name == "random_forest":

        numeric = SimpleImputer(
            strategy="median",
            add_indicator=True
        )

        estimator = RandomForestRegressor(
            n_estimators=100,
            max_depth=14,
            min_samples_leaf=5,
            max_features=0.8,
            random_state=SEED,
            n_jobs=N_JOBS
        )

    elif name == "xgboost":

        numeric = "passthrough"

        estimator = XGBRegressor(
            objective="reg:squarederror",
            n_estimators=300,
            max_depth=6,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            reg_lambda=1.0,
            tree_method="hist",
            device="cpu",
            random_state=SEED,
            n_jobs=N_JOBS
        )

    else:
        raise ValueError(name)

    preprocessor = ColumnTransformer([
        ("numeric", numeric, NUMERIC),
        ("institution", OneHotEncoder(
            handle_unknown="ignore",
            sparse_output=False
        ), CATEGORICAL)
    ])

    return Pipeline([
        ("preprocessor", preprocessor),
        ("model", estimator)
    ])


def calculate_metrics(actual, predicted):

    error = actual - predicted

    return {
        "mae_mbps": float(np.mean(np.abs(error))),
        "rmse_mbps": float(
            np.sqrt(np.mean(error ** 2))
        ),
        "wape_pct": float(
            np.sum(np.abs(error))
            / np.sum(np.abs(actual)) * 100
        )
    }


results = []
site_results = []
horizon_results = []

predictions = common[
    keys + [TARGET] + baseline_cols
].copy()

baseline_metrics = calculate_metrics(
    y_val,
    common["daily_naive"].to_numpy() * 1000
)

best_wape = float("inf")
best_name = None

for model_name in [
    "ridge",
    "random_forest",
    "xgboost"
]:

    for transform in ["raw", "log"]:

        run_name = f"{model_name}_{transform}"

        print("\n" + "=" * 60)
        print("Training:", run_name, flush=True)
        print("=" * 60)

        model = make_model(model_name)

        target = (
            np.log1p(y_train)
            if transform == "log"
            else y_train
        )

        start = time.perf_counter()

        model.fit(X_train, target)

        fit_seconds = time.perf_counter() - start

        start = time.perf_counter()

        pred = model.predict(X_val)

        if transform == "log":
            pred = np.expm1(pred)

        pred = np.maximum(pred, 0)

        predict_seconds = time.perf_counter() - start

        assert np.isfinite(pred).all()

        metrics = calculate_metrics(y_val, pred)

        improvement = (
            1 - metrics["wape_pct"]
            / baseline_metrics["wape_pct"]
        ) * 100

        result = {
            "model": run_name,
            "split": "validation",
            "evaluated_rows": len(y_val),
            **metrics,
            "baseline_improvement_pct": improvement,
            "fit_seconds": fit_seconds,
            "predict_seconds": predict_seconds
        }

        results.append(result)

        # Store forecasts in Gbps.
        predictions[run_name] = pred / 1000

        for institution in common["id_institution"].unique():

            mask = (
                common["id_institution"].to_numpy()
                == institution
            )

            site_results.append({
                "model": run_name,
                "id_institution": int(institution),
                **calculate_metrics(
                    y_val[mask], pred[mask]
                )
            })

        for horizon in range(1, 25):

            mask = (
                common["horizon"].to_numpy()
                == horizon
            )

            horizon_results.append({
                "model": run_name,
                "horizon": horizon,
                **calculate_metrics(
                    y_val[mask], pred[mask]
                )
            })

        print(json.dumps(result, indent=2))

        if metrics["wape_pct"] < best_wape:

            best_wape = metrics["wape_pct"]
            best_name = run_name

            artifact = {
                "model": model,
                "model_name": run_name,
                "target_transform": transform,
                "training_target_unit": "Mbps",
                "output_unit": "Gbps",
                "feature_columns": FEATURES,
                "validation_metrics": metrics
            }

            joblib.dump(
                artifact,
                MODEL_DIR / "best_model.joblib",
                compress=3
            )

            print("New best model saved.")

        # Save intermediate results after every model.
        pd.DataFrame(results).sort_values(
            "wape_pct"
        ).to_csv(
            METRIC_DIR / "model_comparison.csv",
            index=False
        )

        del model


summary = pd.DataFrame(results).sort_values(
    "wape_pct"
)

pd.DataFrame(site_results).to_csv(
    METRIC_DIR / "model_by_institution.csv",
    index=False
)

pd.DataFrame(horizon_results).to_csv(
    METRIC_DIR / "model_by_horizon.csv",
    index=False
)

predictions.to_parquet(
    ROOT / "data/processed/model_predictions.parquet",
    index=False
)

metadata = {
    "best_model": best_name,
    "best_validation_wape_pct": best_wape,
    "baseline": baseline_metrics,
    "training_rows": len(train),
    "validation_rows": len(common),
    "feature_count": len(FEATURES),
    "feature_columns": FEATURES,
    "forecast_horizon_hours": 24,
    "random_state": SEED
}

with (METRIC_DIR / "model_metadata.json").open("w") as f:
    json.dump(metadata, f, indent=2)

print("\n=== FINAL MODEL COMPARISON ===")
print(summary.to_string(index=False))

print("\n=== BASELINE ===")
print(json.dumps(baseline_metrics, indent=2))

print("\nBest model:", best_name)
print("Best validation WAPE:", round(best_wape, 4))

print("\nTraining completed successfully.")
