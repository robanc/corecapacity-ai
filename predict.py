"""Standalone CoreCapacity AI prediction interface."""

import argparse
import json

from src.inference import ForecastEngine

from src.capacity_planner import (
    assess_capacity,
    summarize_capacity
)


def predict(
    engine,
    institution,
    forecast_origin,
    capacity_mbps,
    quantile="p90"
):

    forecast = engine.forecast(
        institution=institution,
        forecast_origin=forecast_origin,
        quantile=quantile
    )

    assessed = assess_capacity(
        forecast,
        capacity_mbps
    )

    summary = summarize_capacity(
        forecast,
        capacity_mbps
    )

    records = json.loads(
        assessed.to_json(
            orient="records",
            date_format="iso"
        )
    )

    return {
        "model": engine.model_name,
        "id_institution": institution,
        "forecast_origin": engine.normalize_origin(
            forecast_origin
        ).isoformat(),
        "planning_quantile": quantile,
        "capacity_assumption": "user_provided",
        "forecast_type": "hourly_average_throughput",
        "summary": summary,
        "forecast": records
    }


def main():

    parser = argparse.ArgumentParser(
        description="CoreCapacity AI traffic forecasting"
    )

    parser.add_argument(
        "--institution",
        type=int,
        required=True
    )

    parser.add_argument(
        "--origin",
        required=True
    )

    parser.add_argument(
        "--capacity",
        type=float,
        required=True
    )

    parser.add_argument(
        "--quantile",
        choices=["p80", "p90", "p95"],
        default="p90"
    )

    args = parser.parse_args()

    engine = ForecastEngine()

    result = predict(
        engine=engine,
        institution=args.institution,
        forecast_origin=args.origin,
        capacity_mbps=args.capacity,
        quantile=args.quantile
    )

    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
