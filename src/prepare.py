"""Prepare hourly network traffic data for forecasting."""

from pathlib import Path

import numpy as np
import pandas as pd
import tables
import yaml


ROOT = Path(__file__).resolve().parents[1]

with (ROOT / "config/config.yaml").open() as f:
    CFG = yaml.safe_load(f)

RAW = ROOT / CFG["dataset"]["raw_dir"]
PROCESSED = ROOT / CFG["dataset"]["processed_dir"]
REPORTS = ROOT / "reports"

PROCESSED.mkdir(parents=True, exist_ok=True)
REPORTS.mkdir(parents=True, exist_ok=True)

path = next(RAW.rglob(
    "CESNET-TimeSeries26-institutions-1_hour.h5"
))

print("Reading:", path, flush=True)

profiles = []
selected_frames = []

with tables.open_file(str(path), mode="r") as h5:

    traffic = h5.root.institutions.agg_1_hour

    ranges = pd.DataFrame(
        h5.root.institutions.id_ranges_agg_1_hour.read()
    )

    times = pd.DataFrame(
        h5.root.times.times_1_hour.read()
    )

    times["timestamp"] = pd.to_datetime(
        times["time"], unit="s", utc=True
    )

    times = times.sort_values("timestamp")

    assert times["id_time"].is_unique
    assert times["timestamp"].is_unique

    timeline = pd.date_range(
        times["timestamp"].min(),
        times["timestamp"].max(),
        freq="h"
    )

    n_hours = len(timeline)

    train_end = timeline[int(n_hours * 0.70)]
    val_end = timeline[int(n_hours * 0.85)]

    time_map = times.set_index("id_time")["timestamp"]

    train_hours = int(n_hours * 0.70)

    print("Institutions:", len(ranges))
    print("Timestamp records:", len(times))
    print("Expected hourly slots:", n_hours)
    print("Train ends:", train_end)
    print("Validation ends:", val_end)

    print("\nProfiling institutions...", flush=True)

    for row in ranges.itertuples(index=False):

        start = int(row.start)
        end = int(row.end)
        institution = int(row.id_institution)

        records = traffic.read(start, end)

        assert np.all(
            records["id_institution"] == institution
        )

        df = pd.DataFrame(records)

        df["timestamp"] = df["id_time"].map(time_map)

        assert df["timestamp"].notna().all()
        assert df["timestamp"].is_unique

        train = df[df["timestamp"] < train_end]

        train_bytes = train["n_bytes"].astype("float64")

        profiles.append({
            "id_institution": institution,
            "total_records": len(df),
            "train_records": len(train),
            "train_coverage": len(train) / train_hours,
            "train_zero_ratio": (
                float((train_bytes == 0).mean())
                if len(train) else np.nan
            ),
            "train_mean_gbps": (
                train_bytes.mean() * 8 / 3.6e12
            ),
            "train_p95_gbps": (
                train_bytes.quantile(0.95) * 8 / 3.6e12
            ),
        })

    profile = pd.DataFrame(profiles)

    profile.to_csv(
        REPORTS / "institution_profiles.csv",
        index=False
    )

    eligible = profile[
        (profile["train_coverage"] >=
         CFG["dataset"]["min_train_coverage"])
        & (profile["train_zero_ratio"] <= 0.05)
        & (profile["train_mean_gbps"] > 0)
    ].copy()

    selected = eligible.sort_values(
        "train_mean_gbps",
        ascending=False
    ).head(CFG["dataset"]["num_institutions"])

    if len(selected) < CFG["dataset"]["num_institutions"]:
        raise ValueError(
            "Insufficient eligible institutions."
        )

    selected.to_csv(
        REPORTS / "selected_institutions.csv",
        index=False
    )

    selected_ids = selected["id_institution"].tolist()

    print("\nSelected institutions:")
    print(selected.to_string(index=False))

    for institution in selected_ids:

        row = ranges.loc[
            ranges["id_institution"] == institution
        ].iloc[0]

        records = traffic.read(
            int(row["start"]),
            int(row["end"])
        )

        df = pd.DataFrame(records)

        df["timestamp"] = df["id_time"].map(time_map)

        df["is_observed"] = True

        df = (
            df.set_index("timestamp")
            .sort_index()
            .reindex(timeline)
        )

        df.index.name = "timestamp"

        df["id_institution"] = institution

        df["is_observed"] = (
            df["is_observed"].eq(True)
        )

        df["throughput_gbps"] = (
            df["n_bytes"].astype("float64")
            * 8 / 3.6e12
        )

        df = df.reset_index()

        df["split"] = np.select(
            [
                df["timestamp"] < train_end,
                df["timestamp"] < val_end
            ],
            ["train", "validation"],
            default="test"
        )

        selected_frames.append(df)

        print(
            f"Prepared institution {institution}: "
            f"{len(df):,} rows"
        )

    outages = pd.DataFrame(h5.root.outages.read())

    for col in outages.select_dtypes(
        include=["object", "str"]
    ).columns:
        outages[col] = outages[col].map(
            lambda x: x.decode()
            if isinstance(x, bytes) else x
        )

    for col in ["last_data_before", "data_resumed"]:
        outages[col] = pd.to_datetime(
            outages[col], unit="s", utc=True
        )

    outages.to_csv(
        REPORTS / "dataset_outages.csv",
        index=False
    )

data = pd.concat(selected_frames, ignore_index=True)

data = data.sort_values(
    ["id_institution", "timestamp"]
).reset_index(drop=True)

assert not data.duplicated(
    ["id_institution", "timestamp"]
).any()

output = PROCESSED / "hourly_traffic.parquet"

data.to_parquet(output, index=False)

print("\n=== PREPARATION SUMMARY ===")
print("Shape:", data.shape)
print("Institutions:", data["id_institution"].nunique())
print("Start:", data["timestamp"].min())
print("End:", data["timestamp"].max())
print("Missing observations:", (~data["is_observed"]).sum())
print("Missing target values:", data["throughput_gbps"].isna().sum())

print("\nSplit counts:")
print(data["split"].value_counts())

print("\nTarget statistics:")
print(data["throughput_gbps"].describe())

print("\nSample records:")
print(data[
    ["timestamp", "id_institution", "n_bytes",
     "throughput_gbps", "is_observed", "split"]
].head(10).to_string(index=False))

print("\nSaved:", output)
print("Size MiB:", round(output.stat().st_size / 1024**2, 2))
