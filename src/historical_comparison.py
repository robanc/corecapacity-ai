"""Retrospective evaluation of network traffic forecasts."""

import numpy as np
import pandas as pd

from predict import predict


def compare_history(
    engine,
    institution,
    forecast_origin,
    capacity_mbps,
    quantile="p90"
):
    # Generate the forecast before retrieving actual outcomes.
    result = predict(
        engine=engine,
        institution=institution,
        forecast_origin=forecast_origin,
        capacity_mbps=capacity_mbps,
        quantile=quantile
    )

    forecast = pd.DataFrame(result["forecast"])

    forecast["timestamp"] = pd.to_datetime(
        forecast["timestamp"],
        utc=True
    )

    # Actual measurements are used only for evaluation.
    actual = engine.history.loc[
        engine.history["id_institution"] == institution,
        ["timestamp", "throughput_gbps"]
    ].copy()

    actual["actual_mbps"] = (
        actual["throughput_gbps"] * 1000
    )

    comparison = forecast.merge(
        actual[["timestamp", "actual_mbps"]],
        on="timestamp",
        how="left",
        validate="one_to_one"
    )

    comparison["is_observed"] = (
        comparison["actual_mbps"].notna()
    )

    comparison["error_mbps"] = (
        comparison["point_forecast_mbps"]
        - comparison["actual_mbps"]
    )

    comparison["absolute_error_mbps"] = (
        comparison["error_mbps"].abs()
    )

    comparison["actual_utilization_pct"] = (
        comparison["actual_mbps"]
        / capacity_mbps * 100
    )

    observed = comparison.loc[
        comparison["is_observed"]
    ].copy()

    count = len(observed)

    metrics = {
        "forecast_hours": len(comparison),
        "observed_hours": count,
        "missing_hours": len(comparison) - count,
        "observation_coverage_pct": (
            count / len(comparison) * 100
        ),
        "mae_mbps": None,
        "rmse_mbps": None,
        "wape_pct": None,
        "bias_pct": None,
        "planning_coverage_pct": None,
        "actual_peak_mbps": None,
        "actual_peak_utilization_pct": None,
        "actual_over_capacity_hours": None
    }

    if count:
        errors = observed["error_mbps"]
        total_actual = observed["actual_mbps"].abs().sum()

        metrics.update({
            "mae_mbps": float(errors.abs().mean()),
            "rmse_mbps": float(
                np.sqrt((errors ** 2).mean())
            ),
            "planning_coverage_pct": float(
                (
                    observed["actual_mbps"]
                    <= observed["planning_forecast_mbps"]
                ).mean() * 100
            ),
            "actual_peak_mbps": float(
                observed["actual_mbps"].max()
            ),
            "actual_peak_utilization_pct": float(
                observed["actual_utilization_pct"].max()
            ),
            "actual_over_capacity_hours": int(
                (
                    observed["actual_mbps"]
                    > capacity_mbps
                ).sum()
            )
        })

        if total_actual > 0:
            metrics["wape_pct"] = float(
                errors.abs().sum() / total_actual * 100
            )

            metrics["bias_pct"] = float(
                errors.sum() / total_actual * 100
            )

    comparison["timestamp"] = (
        comparison["timestamp"].map(
            lambda value: value.isoformat()
        )
    )

    columns = [
        "timestamp",
        "horizon",
        "point_forecast_mbps",
        "planning_forecast_mbps",
        "actual_mbps",
        "is_observed",
        "error_mbps",
        "absolute_error_mbps",
        "actual_utilization_pct",
        "planning_utilization_pct",
        "capacity_status"
    ]

    # Convert missing observations to JSON-compatible null.
    records = comparison[columns].astype(object)
    records = records.where(pd.notna(records), None)

    return {
        "model": result["model"],
        "id_institution": institution,
        "forecast_origin": result["forecast_origin"],
        "capacity_mbps": capacity_mbps,
        "planning_quantile": quantile,
        "evaluation_type": "retrospective",
        "metrics": metrics,
        "comparison": records.to_dict(orient="records")
    }
