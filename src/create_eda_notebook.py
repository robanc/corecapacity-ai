"""Generate the exploratory data analysis notebook."""

from pathlib import Path
import nbformat as nbf

nb = nbf.v4.new_notebook()

cells = []

def md(text):
    cells.append(nbf.v4.new_markdown_cell(text))

def code(text):
    cells.append(nbf.v4.new_code_cell(text))

md("""# CoreCapacity AI
## Exploratory Data Analysis

**ML Zoomcamp Capstone Project**

Author: Rolando Bancod

### Business objective

Forecast hourly network traffic demand for the next
24 hours to support proactive network capacity planning.

Dataset: CESNET-TimeSeries26.

The dataset represents research and education network
traffic, not a commercial 5G packet core network.
""")

md("## 1. Load prepared dataset")

code("""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

ROOT = Path.cwd()

if not (ROOT / "data").exists():
    ROOT = ROOT.parent

FIGURES = ROOT / "reports/figures"
FIGURES.mkdir(parents=True, exist_ok=True)

sns.set_theme(style="whitegrid")

df = pd.read_parquet(
    ROOT / "data/processed/hourly_traffic.parquet"
)

train = df[df["split"] == "train"].copy()

print("Dataset shape:", df.shape)
print("Training shape:", train.shape)

train[["timestamp", "id_institution", "n_bytes", "throughput_gbps", "split"]].head()
""")

md("## 2. Data quality and missing observations")

code("""
quality = df.groupby("split").agg(
    rows=("timestamp", "size"),
    observed=("is_observed", "sum")
)

quality["missing"] = quality["rows"] - quality["observed"]
quality["coverage_pct"] = (
    quality["observed"] / quality["rows"] * 100
)

quality
""")

code("""
coverage = df.pivot_table(
    index="id_institution",
    columns="split",
    values="is_observed",
    aggfunc="mean"
) * 100

plt.figure(figsize=(8, 6))
sns.heatmap(coverage, annot=True, fmt=".2f", cmap="YlGn")
plt.title("Data Coverage by Institution and Split (%)")
plt.tight_layout()
plt.savefig(FIGURES / "data_coverage.png", dpi=150)
plt.show()
""")

md("## 3. Training target distribution")

code("""
train["throughput_mbps"] = (
    train["throughput_gbps"] * 1000
)

train["throughput_mbps"].describe(
    percentiles=[0.5, 0.9, 0.95, 0.99, 0.999]
)
""")

code("""
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

sns.histplot(
    train["throughput_mbps"].dropna(),
    bins=80,
    ax=axes[0]
)
axes[0].set_title("Hourly Traffic Distribution")

sns.histplot(
    np.log1p(train["throughput_mbps"].dropna()),
    bins=80,
    ax=axes[1]
)
axes[1].set_title("Log-transformed Traffic Distribution")

plt.tight_layout()
plt.savefig(FIGURES / "target_distribution.png", dpi=150)
plt.show()
""")

md("## 4. Traffic demand by institution")

code("""
summary = train.groupby("id_institution").agg(
    mean_mbps=("throughput_mbps", "mean"),
    median_mbps=("throughput_mbps", "median"),
    p95_mbps=("throughput_mbps",
              lambda x: x.quantile(0.95)),
    max_mbps=("throughput_mbps", "max")
).sort_values("mean_mbps", ascending=False)

summary
""")

code("""
summary[["mean_mbps", "p95_mbps"]].plot(
    kind="bar",
    figsize=(12, 5)
)

plt.ylabel("Throughput (Mbps)")
plt.title("Average and P95 Traffic by Institution")
plt.tight_layout()
plt.savefig(FIGURES / "institution_traffic.png", dpi=150)
plt.show()
""")

md("## 5. Historical traffic trends")

code("""
daily = (
    train.set_index("timestamp")
    .groupby("id_institution")["throughput_mbps"]
    .resample("1D")
    .mean()
    .unstack(0)
)

daily.plot(figsize=(15, 6), alpha=0.8)

plt.ylabel("Average daily throughput (Mbps)")
plt.title("Historical Network Traffic Trends")
plt.tight_layout()
plt.savefig(FIGURES / "daily_traffic.png", dpi=150)
plt.show()
""")

md("## 6. Daily and weekly seasonality")

code("""
local_time = train["timestamp"].dt.tz_convert(
    "Europe/Prague"
)

train["hour"] = local_time.dt.hour
train["day_of_week"] = local_time.dt.day_of_week

hourly = train.groupby(
    ["hour", "id_institution"]
)["throughput_mbps"].mean().unstack()

hourly.plot(figsize=(12, 5), marker="o")

plt.xticks(range(24))
plt.ylabel("Mean throughput (Mbps)")
plt.xlabel("Local hour")
plt.title("Daily Traffic Seasonality")
plt.tight_layout()
plt.savefig(FIGURES / "hourly_seasonality.png", dpi=150)
plt.show()
""")

code("""
weekly = train.groupby(
    ["day_of_week", "id_institution"]
)["throughput_mbps"].mean().unstack()

weekly.index = [
    "Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"
]

weekly.plot(figsize=(12, 5), marker="o")

plt.ylabel("Mean throughput (Mbps)")
plt.title("Weekly Traffic Seasonality")
plt.tight_layout()
plt.savefig(FIGURES / "weekly_seasonality.png", dpi=150)
plt.show()
""")

md("## 7. Hour-of-week traffic patterns")

code("""
site = train[train["id_institution"] == 2]

heatmap = site.pivot_table(
    index="day_of_week",
    columns="hour",
    values="throughput_mbps",
    aggfunc="mean"
)

plt.figure(figsize=(15, 5))
sns.heatmap(heatmap, cmap="YlOrRd")

plt.yticks(
    np.arange(7) + 0.5,
    ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"],
    rotation=0
)

plt.title("Institution 2: Hour-of-Week Traffic Pattern")
plt.tight_layout()
plt.savefig(FIGURES / "traffic_heatmap.png", dpi=150)
plt.show()
""")

md("## 8. Autocorrelation and historical lags")

code("""
lags = [1, 6, 12, 24, 48, 72, 168, 336]

correlations = {}

for institution, group in train.groupby("id_institution"):
    series = group.sort_values(
        "timestamp"
    )["throughput_mbps"]

    correlations[institution] = {
        lag: series.autocorr(lag)
        for lag in lags
    }

lag_corr = pd.DataFrame(correlations).T

plt.figure(figsize=(10, 6))
sns.heatmap(
    lag_corr,
    annot=True,
    fmt=".2f",
    cmap="coolwarm",
    vmin=-1,
    vmax=1
)

plt.xlabel("Lag (hours)")
plt.ylabel("Institution")
plt.title("Traffic Autocorrelation")
plt.tight_layout()
plt.savefig(FIGURES / "lag_correlation.png", dpi=150)
plt.show()

lag_corr
""")

md("## 9. Training feature correlations")

code("""
features = [
    "throughput_gbps",
    "n_packets",
    "n_flows",
    "avg_duration",
    "avg_ttl",
    "dir_ratio_bytes",
    "tcp_udp_ratio_bytes"
]

corr = train[features].corr()

plt.figure(figsize=(9, 7))
sns.heatmap(
    corr,
    annot=True,
    fmt=".2f",
    cmap="coolwarm",
    vmin=-1,
    vmax=1
)

plt.title("Training Feature Correlations")
plt.tight_layout()
plt.savefig(FIGURES / "feature_correlation.png", dpi=150)
plt.show()
""")

md("""## 10. Modeling considerations

- Preserve missing observations as missing values.
- Use chronological train, validation and test splits.
- Investigate daily and weekly seasonality.
- Evaluate seasonal naive forecasting baselines.
- Compare Ridge, Random Forest and XGBoost.
- Use historical traffic features only when they
  are available at the forecast origin.
- Do not use contemporaneous packet or flow counts
  to predict future throughput.
- Reserve test-period performance for final evaluation.

EDA findings will be finalized after reviewing
the generated charts and statistics.
""")

nb["cells"] = cells

nb["metadata"] = {
    "kernelspec": {
        "display_name": "Python 3",
        "language": "python",
        "name": "python3"
    }
}

output = Path("notebooks/01_eda.ipynb")
output.parent.mkdir(parents=True, exist_ok=True)

nbf.write(nb, output)

print("Created:", output)
print("Notebook cells:", len(cells))
