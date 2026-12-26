"""Network capacity planning calculations."""

from pathlib import Path
import math

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]

with (ROOT / "config/config.yaml").open() as f:
    CFG = yaml.safe_load(f)

WARNING = CFG["capacity"]["warning_threshold"]
CRITICAL = CFG["capacity"]["critical_threshold"]


def assess_capacity(
    forecast,
    capacity_mbps,
    warning_threshold=WARNING,
    critical_threshold=CRITICAL
):

    capacity_mbps = float(capacity_mbps)

    if not math.isfinite(capacity_mbps) or capacity_mbps <= 0:
        raise ValueError(
            "Provisioned capacity must be finite and positive"
        )

    if not 0 < warning_threshold < critical_threshold <= 1:
        raise ValueError("Invalid utilization thresholds")

    if forecast.empty:
        raise ValueError("Forecast cannot be empty")

    result = forecast.copy()

    columns = [
        "point_forecast_mbps",
        "planning_forecast_mbps"
    ]

    values = result[columns].to_numpy(dtype=float)

    if not np.isfinite(values).all() or (values < 0).any():
        raise ValueError("Invalid forecast demand")

    result["point_utilization_pct"] = (
        result["point_forecast_mbps"]
        / capacity_mbps * 100
    )

    result["planning_utilization_pct"] = (
        result["planning_forecast_mbps"]
        / capacity_mbps * 100
    )

    utilization = result["planning_utilization_pct"]

    result["capacity_status"] = np.select(
        [
            utilization >= critical_threshold * 100,
            utilization >= warning_threshold * 100
        ],
        ["critical", "warning"],
        default="normal"
    )

    result["available_headroom_mbps"] = (
        capacity_mbps
        - result["planning_forecast_mbps"]
    )

    result["recommended_capacity_mbps"] = np.ceil(
        result["planning_forecast_mbps"]
        / warning_threshold
    )

    return result


def summarize_capacity(
    forecast,
    capacity_mbps,
    warning_threshold=WARNING,
    critical_threshold=CRITICAL
):

    assessed = assess_capacity(
        forecast,
        capacity_mbps,
        warning_threshold,
        critical_threshold
    )

    peak_index = assessed[
        "planning_forecast_mbps"
    ].idxmax()

    peak = assessed.loc[peak_index]

    recommended = int(
        peak["recommended_capacity_mbps"]
    )

    additional = max(
        0.0,
        recommended - float(capacity_mbps)
    )

    status = str(peak["capacity_status"])

    recommendations = {
        "normal": (
            "Assumed capacity is sufficient for the "
            "planning forecast. Continue monitoring."
        ),
        "warning": (
            "Review capacity headroom and prepare "
            "for possible expansion."
        ),
        "critical": (
            "Prioritize capacity review and validate "
            "demand against operational measurements."
        )
    }

    return {
        "capacity_mbps": float(capacity_mbps),
        "forecast_hours": len(assessed),
        "peak_point_forecast_mbps": float(
            assessed["point_forecast_mbps"].max()
        ),
        "peak_planning_forecast_mbps": float(
            peak["planning_forecast_mbps"]
        ),
        "peak_planning_timestamp": str(
            peak["timestamp"]
        ),
        "peak_planning_utilization_pct": float(
            peak["planning_utilization_pct"]
        ),
        "normal_hours": int(
            (assessed["capacity_status"] == "normal").sum()
        ),
        "warning_hours": int(
            (assessed["capacity_status"] == "warning").sum()
        ),
        "critical_hours": int(
            (assessed["capacity_status"] == "critical").sum()
        ),
        "over_capacity_hours": int(
            (assessed["planning_utilization_pct"] > 100).sum()
        ),
        "overall_status": status,
        "recommended_capacity_mbps": recommended,
        "additional_capacity_mbps": additional,
        "recommendation": recommendations[status]
    }
