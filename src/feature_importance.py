"""Analyze the frozen XGBoost model using validation data only."""

from pathlib import Path
import hashlib
import json
import time

import joblib
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]

MODEL_PATH = ROOT / "models/tuned_best_model.joblib"
DATA = ROOT / "data/processed"
METRICS = ROOT / "reports/metrics"
FIGURES = ROOT / "reports/figures"

SEED = 42
N_REPEATS = 5
TARGET = "throughput_gbps"

METRICS.mkdir(parents=True, exist_ok=True)
FIGURES.mkdir(parents=True, exist_ok=True)


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def predict_mbps(model, X):
    prediction = np.maximum(
        np.expm1(model.predict(X)),
        0
    )

    assert np.isfinite(prediction).all()

    return prediction


def wape(actual, predicted):
    denominator = np.abs(actual).sum()

    assert denominator > 0

    return float(
        np.abs(actual - predicted).sum()
        / denominator * 100
    )


def save_chart(df, value, label, title, filename,
               error=None):

    top = df.head(15).sort_values(value)

    fig, ax = plt.subplots(figsize=(11, 7))

    ax.barh(
        top["feature"],
        top[value],
        xerr=top[error] if error else None,
        color="#2563EB",
        capsize=3 if error else 0
    )

    ax.axvline(0, color="gray", linewidth=0.8)
    ax.set_xlabel(label)
    ax.set_ylabel("")
    ax.set_title(title)
    ax.grid(axis="x", alpha=0.25)
    ax.set_axisbelow(True)

    fig.tight_layout()

    fig.savefig(
        FIGURES / filename,
        dpi=150,
        bbox_inches="tight"
    )

    plt.close(fig)


def main():

    start = time.perf_counter()

    original_hash = sha256(MODEL_PATH)

    artifact = joblib.load(MODEL_PATH)

    pipeline = artifact["model"]
    features = artifact["feature_columns"]

    preprocessor = pipeline.named_steps["preprocessor"]
    estimator = pipeline.named_steps["model"]

    assert artifact["target_transform"] == "log"
    assert len(features) == 36

    print("=== MODEL INFORMATION ===")
    print("Model:", artifact["model_name"])
    print("Original features:", len(features))
    print("Target transformation:", artifact["target_transform"])

    # Reconstruct the same validation subset used in tuning.

    df = pd.read_parquet(
        DATA / "forecast_features.parquet"
    )

    baseline = pd.read_parquet(
        DATA / "baseline_predictions.parquet"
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
    assert common["split"].eq("validation").all()

    X = common[features].reset_index(drop=True)
    y = common[TARGET].to_numpy() * 1000

    base_prediction = predict_mbps(pipeline, X)
    base_wape = wape(y, base_prediction)

    expected_wape = artifact[
        "validation_metrics"
    ]["wape_pct"]

    assert np.isclose(
        base_wape,
        expected_wape,
        atol=1e-4,
        rtol=0
    ), (base_wape, expected_wape)

    print("\n=== VALIDATION BASELINE ===")
    print("Validation rows:", len(common))
    print("Baseline WAPE:", round(base_wape, 6))
    print("Saved WAPE:", round(expected_wape, 6))
    print("Validation parity: PASS")

    # Method 1: XGBoost split importance.

    transformed_names = list(
        preprocessor.get_feature_names_out()
    )

    booster = estimator.get_booster()

    assert len(transformed_names) == 45
    assert booster.num_features() == len(transformed_names)

    gain_scores = booster.get_score(
        importance_type="gain"
    )

    total_gain_scores = booster.get_score(
        importance_type="total_gain"
    )

    split_scores = booster.get_score(
        importance_type="weight"
    )

    booster_names = booster.feature_names

    if booster_names is None:
        booster_names = [
            f"f{i}" for i in range(len(transformed_names))
        ]

    assert len(booster_names) == len(transformed_names)

    gain_rows = []

    for name, booster_name in zip(
        transformed_names,
        booster_names
    ):

        if name.startswith("institution__"):
            original_feature = "id_institution"
        else:
            original_feature = name.split("__", 1)[-1]

        assert original_feature in features

        gain_rows.append({
            "transformed_feature": name,
            "feature": original_feature,
            "gain": gain_scores.get(booster_name, 0.0),
            "total_gain": total_gain_scores.get(
                booster_name, 0.0
            ),
            "split_count": split_scores.get(
                booster_name, 0.0
            )
        })

    transformed_gain = pd.DataFrame(gain_rows)

    transformed_gain = transformed_gain.sort_values(
        "gain", ascending=False
    )

    transformed_gain.to_csv(
        METRICS / "feature_importance_gain_transformed.csv",
        index=False
    )

    # Total gain is additive across encoded features.
    # Average gain is not additive.

    grouped_gain = transformed_gain.groupby(
        "feature", as_index=False
    ).agg(
        total_gain=("total_gain", "sum"),
        split_count=("split_count", "sum")
    )

    assert grouped_gain["total_gain"].sum() > 0

    grouped_gain["total_gain_pct"] = (
        grouped_gain["total_gain"]
        / grouped_gain["total_gain"].sum()
        * 100
    )

    grouped_gain = grouped_gain.sort_values(
        "total_gain_pct", ascending=False
    ).reset_index(drop=True)

    grouped_gain.insert(
        0, "rank", np.arange(1, len(grouped_gain) + 1)
    )

    assert len(grouped_gain) == 36

    assert np.isclose(
        grouped_gain["total_gain_pct"].sum(),
        100
    )

    grouped_gain.to_csv(
        METRICS / "feature_importance_gain.csv",
        index=False
    )

    print("\n=== TOP 15 GROUPED TOTAL GAIN FEATURES ===")

    print(
        grouped_gain.head(15)
        .round(4)
        .to_string(index=False)
    )

    save_chart(
        grouped_gain,
        "total_gain_pct",
        "Share of total split gain (%)",
        "XGBoost Feature Importance — Grouped Total Gain",
        "feature_importance_gain.png"
    )

    # Method 2: permutation importance on validation data.

    rng = np.random.default_rng(SEED)

    permutations = [
        rng.permutation(len(X))
        for _ in range(N_REPEATS)
    ]

    permutation_rows = []

    print("\n=== PERMUTATION IMPORTANCE ===")

    for i, feature in enumerate(features, start=1):

        X_permuted = X.copy()

        original_values = X[feature].to_numpy()

        scores = []

        for indices in permutations:

            X_permuted[feature] = original_values[indices]

            prediction = predict_mbps(
                pipeline,
                X_permuted
            )

            scores.append(
                wape(y, prediction)
            )

        scores = np.asarray(scores)

        changes = scores - base_wape

        permutation_rows.append({
            "feature": feature,
            "baseline_wape_pct": base_wape,
            "permuted_wape_mean_pct": float(scores.mean()),
            "wape_increase_mean_pp": float(changes.mean()),
            "wape_increase_std_pp": float(changes.std()),
            "n_repeats": N_REPEATS
        })

        print(
            f"[{i:02d}/{len(features)}] "
            f"{feature:24s} "
            f"Delta WAPE: {changes.mean():+.4f} pp",
            flush=True
        )

    permutation = pd.DataFrame(
        permutation_rows
    ).sort_values(
        "wape_increase_mean_pp",
        ascending=False
    ).reset_index(drop=True)

    permutation.insert(
        0, "rank", np.arange(1, len(permutation) + 1)
    )

    assert len(permutation) == 36

    permutation.to_csv(
        METRICS / "feature_importance_permutation.csv",
        index=False
    )

    save_chart(
        permutation,
        "wape_increase_mean_pp",
        "Increase in validation WAPE (percentage points)",
        "Permutation Feature Importance — Validation Data",
        "feature_importance_permutation.png",
        error="wape_increase_std_pp"
    )

    print("\n=== TOP 15 PERMUTATION FEATURES ===")

    print(
        permutation.head(15)
        .round(4)
        .to_string(index=False)
    )

    # Confirm the trained artifact has not changed.

    final_hash = sha256(MODEL_PATH)

    assert original_hash == final_hash

    elapsed = time.perf_counter() - start

    metadata = {
        "model": artifact["model_name"],
        "model_sha256": final_hash,
        "evaluation_split": "validation",
        "validation_rows": len(common),
        "baseline_wape_pct": base_wape,
        "original_features": len(features),
        "transformed_features": len(transformed_names),
        "permutation_repeats": N_REPEATS,
        "random_state": SEED,
        "permutation_predictions": len(features) * N_REPEATS,
        "top_gain_feature": grouped_gain.iloc[0]["feature"],
        "top_permutation_feature": permutation.iloc[0]["feature"],
        "model_unchanged": True,
        "test_data_used": False,
        "elapsed_seconds": elapsed
    }

    with (
        METRICS / "feature_importance_metadata.json"
    ).open("w") as f:
        json.dump(metadata, f, indent=2)

    print("\n=== ANALYSIS SUMMARY ===")
    print(json.dumps(metadata, indent=2))

    print("\nFeature importance analysis completed successfully.")


if __name__ == "__main__":
    main()
