"""Generate the model training and evaluation notebook."""

from pathlib import Path
import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]

nb = nbf.v4.new_notebook()

cells = []

def md(content):
    cells.append(nbf.v4.new_markdown_cell(content))

def code(content):
    cells.append(nbf.v4.new_code_cell(content))


md("""
# CoreCapacity AI
## Model Training, Optimization and Evaluation

**Author:** Rolando Bancod

**Project:** ML Zoomcamp Capstone

### Objectives

- Forecast hourly network throughput for the next 24 hours.
- Compare machine learning models with seasonal baselines.
- Optimize forecasting accuracy using chronological validation.
- Calibrate conservative capacity planning forecasts.
- Evaluate generalization on held-out test data.

This notebook reproduces the analysis of saved experiment
outputs. Model training is performed by the project scripts.
""")

code("""
from pathlib import Path
import json

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from IPython.display import display

ROOT = Path.cwd()

if not (ROOT / "pyproject.toml").exists():
    ROOT = ROOT.parent

assert (ROOT / "pyproject.toml").exists()

METRICS = ROOT / "reports/metrics"
DATA = ROOT / "data/processed"
FIGURES = ROOT / "reports/figures"

FIGURES.mkdir(parents=True, exist_ok=True)

sns.set_theme(style="whitegrid")

def save_plot(name):
    plt.tight_layout()
    plt.savefig(
        FIGURES / name,
        dpi=150,
        bbox_inches="tight"
    )
    plt.show()

print("Project root:", ROOT)
""")

md("""
## 1. Experimental methodology

The dataset is split chronologically into training,
validation and test periods.

Predictors use only information available at the forecast
origin. Each forecast window contains 24 hourly predictions.

Models evaluated:

- Ridge Regression
- Random Forest
- XGBoost

Each model is evaluated using raw and log-transformed
throughput targets.

Model selection uses validation WAPE. The test period is
reserved for final evaluation.
""")

code("""
features = pd.read_parquet(
    DATA / "forecast_features.parquet"
)

display(
    features.groupby("split").agg(
        rows=("timestamp", "size"),
        start=("timestamp", "min"),
        end=("timestamp", "max"),
        observed=("throughput_gbps", "count")
    )
)

print("Feature dataset shape:", features.shape)
""")

md("""
## 2. Initial model comparison

Six model configurations are compared on the same
validation observations.
""")

code("""
comparison = pd.read_csv(
    METRICS / "model_comparison.csv"
).sort_values("wape_pct")

display(comparison.round(3))

plt.figure(figsize=(10, 5))

sns.barplot(
    data=comparison,
    x="wape_pct",
    y="model"
)

plt.axvline(
    33.57716458,
    color="red",
    linestyle="--",
    label="Daily naive baseline"
)

plt.xlabel("Validation WAPE (%)")
plt.ylabel("Model")
plt.title("Initial Forecasting Model Comparison")
plt.legend()

save_plot("model_comparison.png")
""")

md("""
## 3. Hyperparameter optimization

A targeted grid search evaluates 24 XGBoost configurations.

The search varies tree count, maximum depth,
learning rate and minimum child weight.

The final configuration is selected using validation WAPE.
""")

code("""
tuning = pd.read_csv(
    METRICS / "tuning_results.csv"
)

display(
    tuning.sort_values("wape_pct")
    .head(10)
    .round(3)
)

with (METRICS / "tuning_metadata.json").open() as f:
    tuning_meta = json.load(f)

print(json.dumps(
    tuning_meta["best_parameters"],
    indent=2
))

plt.figure(figsize=(12, 5))

plt.plot(
    tuning["trial"],
    tuning["wape_pct"],
    "o",
    alpha=0.7
)

plt.axhline(
    tuning_meta["initial_metrics"]["wape_pct"],
    color="red",
    linestyle="--",
    label="Initial XGBoost"
)

plt.xlabel("Trial")
plt.ylabel("Validation WAPE (%)")
plt.title("XGBoost Hyperparameter Search")
plt.legend()

save_plot("hyperparameter_tuning.png")
""")

md("""
## 4. Capacity-aware calibration

Point forecasts minimize prediction error but can
underestimate high network demand.

Institution-specific validation residual quantiles are
used to construct P80, P90 and P95 planning forecasts.

These are empirical hourly coverage targets, not
guaranteed prediction bounds.
""")

code("""
calibration = pd.read_csv(
    METRICS / "calibration_by_institution.csv"
)

display(calibration.round(3))

plt.figure(figsize=(12, 5))

sns.barplot(
    data=calibration,
    x="id_institution",
    y="margin_mbps",
    hue="quantile"
)

plt.xlabel("Institution")
plt.ylabel("Safety margin (Mbps)")
plt.title("Institution-specific Planning Margins")

save_plot("calibration_margins.png")
""")

md("""
## 5. Final held-out test evaluation

The selected model and calibration margins are frozen
before evaluating the test dataset.

Missing ground-truth targets are excluded.

All point forecasting models are compared using the
same common evaluation observations.
""")

code("""
test = pd.read_csv(
    METRICS / "test_model_comparison.csv"
)

with (METRICS / "test_metadata.json").open() as f:
    test_meta = json.load(f)

display(test.round(3))

print(json.dumps(test_meta, indent=2))
""")

code("""
point_models = test[
    ~test["model"].str.startswith("planning")
].sort_values("wape_pct")

plt.figure(figsize=(10, 5))

sns.barplot(
    data=point_models,
    x="wape_pct",
    y="model"
)

plt.xlabel("Test WAPE (%)")
plt.ylabel("Model")
plt.title("Held-out Test Forecasting Performance")

save_plot("test_model_comparison.png")
""")

md("""
## 6. Forecast generalization

The tuned XGBoost is compared with the initial XGBoost
and daily seasonal naive baseline.

The tuned model remains the selected deployment model
because it was selected using validation data.
""")

code("""
val = pd.read_csv(
    METRICS / "tuned_model_comparison.csv"
)

name_map = {
    "selected_xgboost": "tuned_xgboost"
}

val["model"] = val["model"].replace(name_map)

generalization = val[
    ["model", "wape_pct"]
].merge(
    test[["model", "wape_pct"]],
    on="model",
    suffixes=("_validation", "_test")
)

display(generalization.round(3))

generalization.set_index("model").plot(
    kind="bar",
    figsize=(10, 5),
    rot=0
)

plt.ylabel("WAPE (%)")
plt.title("Validation vs Held-out Test Performance")

save_plot("validation_vs_test.png")
""")

md("""
## 7. Performance by institution and forecast horizon
""")

code("""
sites = pd.read_csv(
    METRICS / "test_by_institution.csv"
)

selected_sites = sites[
    sites["model"].isin([
        "daily_naive",
        "tuned_xgboost"
    ])
]

plt.figure(figsize=(12, 5))

sns.barplot(
    data=selected_sites,
    x="id_institution",
    y="wape_pct",
    hue="model"
)

plt.ylabel("Test WAPE (%)")
plt.xlabel("Institution")
plt.title("Forecast Accuracy by Institution")

save_plot("test_by_institution.png")
""")

code("""
horizons = pd.read_csv(
    METRICS / "test_by_horizon.csv"
)

selected_horizons = horizons[
    horizons["model"].isin([
        "daily_naive",
        "initial_xgboost",
        "tuned_xgboost"
    ])
]

plt.figure(figsize=(12, 5))

sns.lineplot(
    data=selected_horizons,
    x="horizon",
    y="wape_pct",
    hue="model",
    marker="o"
)

plt.xlabel("Forecast horizon (hours)")
plt.ylabel("Test WAPE (%)")
plt.title("Forecast Accuracy by Horizon")

save_plot("test_by_horizon.png")
""")

md("""
## 8. Capacity planning coverage
""")

code("""
cal = pd.read_csv(
    METRICS / "calibration_comparison.csv"
)

cal["model"] = cal["forecast"].map({
    "forecast_mbps": "tuned_xgboost",
    "planning_p80_mbps": "planning_p80",
    "planning_p90_mbps": "planning_p90",
    "planning_p95_mbps": "planning_p95"
})

coverage = cal[
    ["model", "coverage_pct"]
].merge(
    test[["model", "coverage_pct"]],
    on="model",
    suffixes=("_validation", "_test")
)

display(coverage.round(3))

coverage.set_index("model").plot(
    kind="bar",
    figsize=(10, 5),
    rot=0
)

plt.ylabel("Empirical coverage (%)")
plt.ylim(0, 105)
plt.title("Planning Forecast Coverage")

save_plot("planning_coverage.png")
""")

code("""
risk = test[
    test["model"].isin([
        "daily_naive",
        "tuned_xgboost",
        "planning_p80",
        "planning_p90",
        "planning_p95"
    ])
]

display(risk[[
    "model",
    "bias_pct",
    "underprediction_pct",
    "high_traffic_wape_pct",
    "high_traffic_underprediction_pct",
    "high_traffic_bias_pct"
]].round(3))

plt.figure(figsize=(11, 5))

sns.barplot(
    data=risk,
    x="model",
    y="high_traffic_underprediction_pct"
)

plt.xticks(rotation=20)
plt.ylabel("High-traffic underprediction (%)")
plt.title("High-demand Forecasting Risk")

save_plot("high_traffic_risk.png")
""")

md("""
## 9. Example 24-hour test forecast

The first complete observed forecast window for
institution 2 is used for illustration.
""")

code("""
predictions = pd.read_parquet(
    DATA / "test_predictions.parquet"
)

site = predictions[
    predictions["id_institution"] == 2
].sort_values("timestamp")

valid_windows = site.groupby(
    "forecast_origin"
)["actual_mbps"].count()

origin = valid_windows[
    valid_windows == 24
].index[0]

sample = site[
    site["forecast_origin"] == origin
]

plt.figure(figsize=(14, 6))

for col, label in [
    ("actual_mbps", "Actual traffic"),
    ("tuned_xgboost", "Point forecast"),
    ("planning_p90", "P90 planning forecast"),
    ("planning_p95", "P95 planning forecast")
]:
    plt.plot(
        sample["timestamp"],
        sample[col],
        marker="o",
        label=label
    )

plt.xlabel("Timestamp (UTC)")
plt.ylabel("Throughput (Mbps)")
plt.title("Institution 2: 24-hour Test Forecast")
plt.xticks(rotation=30)
plt.legend()

save_plot("sample_test_forecast.png")
""")

md("""
## 10. Test data availability
""")

code("""
availability = pd.DataFrame({
    "category": [
        "Common evaluation rows",
        "Additional observed targets",
        "Missing targets"
    ],
    "rows": [
        test_meta["common_evaluation_rows"],
        test_meta["observed_targets"]
        - test_meta["common_evaluation_rows"],
        test_meta["missing_targets"]
    ]
})

display(availability)

plt.figure(figsize=(10, 4))

sns.barplot(
    data=availability,
    x="rows",
    y="category"
)

plt.title("Held-out Test Data Availability")
plt.xlabel("Institution-hour observations")
plt.ylabel("")

save_plot("test_data_availability.png")
""")

md("""
## 11. Feature importance analysis

Feature importance is evaluated using the frozen,
validation-selected XGBoost model.

Two complementary methods are used:

1. XGBoost grouped total split gain.
2. Permutation importance measured by the increase
   in validation WAPE.

The analysis uses the same common validation subset
as hyperparameter tuning. The held-out test set is
not used, and the trained model is not modified.

The analysis can be reproduced with:

`uv run python src/feature_importance.py`
""")

code("""
gain = pd.read_csv(
    METRICS / "feature_importance_gain.csv"
)

transformed_gain = pd.read_csv(
    METRICS / "feature_importance_gain_transformed.csv"
)

permutation = pd.read_csv(
    METRICS / "feature_importance_permutation.csv"
)

with (
    METRICS / "feature_importance_metadata.json"
).open() as f:
    importance_meta = json.load(f)

display(pd.Series(importance_meta).to_frame("Value"))

assert len(gain) == importance_meta["original_features"]
assert len(permutation) == importance_meta["original_features"]

assert len(transformed_gain) == (
    importance_meta["transformed_features"]
)

assert importance_meta["evaluation_split"] == "validation"
assert importance_meta["model_unchanged"]
assert not importance_meta["test_data_used"]
""")

md("""
### 11.1 XGBoost grouped total gain

Total gain measures the accumulated improvement in
the training objective attributable to splits using
each feature.

The ten one-hot encoded institution indicators are
combined into the original institution feature.
Total gain is additive across these encoded columns.

The percentages represent shares of total split gain,
not shares of forecast accuracy.
""")

code("""
display(gain.head(15).round(4))

from IPython.display import Image

display(Image(
    filename=str(
        FIGURES / "feature_importance_gain.png"
    )
))
""")

md("""
### 11.2 Permutation importance

Each original input feature is independently shuffled
across the common validation observations.

Predictions are inverse-transformed into Mbps before
calculating WAPE.

Five repetitions are performed using random seed 42.
A larger positive increase in WAPE indicates greater
reliance on that feature.

Error bars represent the standard deviation across
permutation repetitions, not confidence intervals.
""")

code("""
display(permutation.head(15).round(4))

display(Image(
    filename=str(
        FIGURES / "feature_importance_permutation.png"
    )
))
""")

md("""
### 11.3 Comparison of importance methods
""")

code("""
importance_comparison = gain[
    ["feature", "rank", "total_gain_pct"]
].merge(
    permutation[[
        "feature",
        "rank",
        "wape_increase_mean_pp",
        "wape_increase_std_pp"
    ]],
    on="feature",
    suffixes=("_gain", "_permutation"),
    validate="one_to_one"
)

display(
    importance_comparison.sort_values(
        "rank_permutation"
    ).head(15).round(4)
)

top_gain = gain.iloc[0]
top_permutation = permutation.iloc[0]

top_three_gain = gain.head(3)[
    "total_gain_pct"
].sum()

relative_error_increase = (
    top_permutation["wape_increase_mean_pp"]
    / importance_meta["baseline_wape_pct"]
    * 100
)

print(
    f"Top gain feature: {top_gain['feature']} "
    f"({top_gain['total_gain_pct']:.2f}%)"
)

print(
    f"Top three gain share: {top_three_gain:.2f}%"
)

print(
    f"Top permutation feature: "
    f"{top_permutation['feature']}"
)

print(
    f"WAPE increase: "
    f"{top_permutation['wape_increase_mean_pp']:.2f} "
    "percentage points"
)

print(
    f"Relative WAPE increase: "
    f"{relative_error_increase:.2f}%"
)
""")

md("""
### 11.4 Network engineering interpretation

The current experiment identifies daily and weekly
traffic lags as major contributors to XGBoost split
gain.

The recent 24-hour rolling traffic average is the
leading feature under permutation importance.

Together, these results indicate that the fitted
model relies on both recurring seasonal patterns
and recent network demand levels.

Time-of-day, institution identity and recent traffic
measurements provide additional predictive information.

### 11.5 Limitations

- Gain and permutation importance measure different
  aspects of fitted model behavior.
- Correlated features may share predictive information.
- Global permutation can disrupt realistic temporal
  and institution-specific feature relationships.
- Small or negative permutation importance does not
  establish that a feature should be removed.
- Feature importance does not establish causality.

The selected model is retained without retraining,
feature removal or additional hyperparameter tuning.
""")

md("""
## 12. Conclusions

### Key findings

- Tuned XGBoost achieved 25.28% validation WAPE.
- Held-out test WAPE was 31.12%.
- Test WAPE improved by 20.07% over daily seasonal naive.
- P90 planning forecasts achieved 86.49% test coverage
  on the common evaluation subset.
- P95 planning forecasts achieved 91.66% coverage.

### Limitations

- Traffic patterns change over time.
- Test data includes significant missing observations.
- High-demand periods remain difficult to predict.
- Calibration coverage deteriorates on unseen data.
- Validation data was reused for model selection and
  residual calibration.
- Hourly average throughput does not represent
  instantaneous peak bandwidth.
- Actual installed network capacity is not available.

### Deployment decision

Retain the validation-selected tuned XGBoost model.

Provide point forecasts and configurable P80, P90
and P95 planning estimates through a prediction API.

Capacity utilization calculations use user-supplied
provisioned capacity.

The application is a decision-support prototype,
not a production-certified capacity planning system.
""")

nb["cells"] = cells

nb["metadata"] = {
    "kernelspec": {
        "display_name": "Python 3",
        "language": "python",
        "name": "python3"
    }
}

output = ROOT / "notebooks/02_model_training.ipynb"

nbf.write(nb, output)

print("Notebook created:", output)
print("Cells:", len(cells))
