"""Request and response schemas for CoreCapacity AI."""

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, Field, AwareDatetime


class ForecastRequest(BaseModel):

    id_institution: int = Field(
        ge=0,
        examples=[2]
    )

    forecast_origin: AwareDatetime = Field(
        examples=["2026-02-01T11:00:00Z"]
    )

    capacity_mbps: float = Field(
        gt=0,
        allow_inf_nan=False,
        examples=[250]
    )

    planning_quantile: Literal[
        "p80", "p90", "p95"
    ] = "p90"


class ForecastHour(BaseModel):

    timestamp: datetime
    forecast_origin: datetime
    id_institution: int
    horizon: int

    point_forecast_mbps: float
    safety_margin_mbps: float
    planning_forecast_mbps: float

    planning_quantile: str

    history_coverage_24_pct: float
    history_coverage_168_pct: float

    point_utilization_pct: float
    planning_utilization_pct: float

    capacity_status: Literal[
        "normal", "warning", "critical"
    ]

    available_headroom_mbps: float
    recommended_capacity_mbps: float


class CapacitySummary(BaseModel):

    capacity_mbps: float
    forecast_hours: int

    peak_point_forecast_mbps: float
    peak_planning_forecast_mbps: float
    peak_planning_timestamp: datetime
    peak_planning_utilization_pct: float

    normal_hours: int
    warning_hours: int
    critical_hours: int
    over_capacity_hours: int

    overall_status: Literal[
        "normal", "warning", "critical"
    ]

    recommended_capacity_mbps: int
    additional_capacity_mbps: float
    recommendation: str


class ForecastResponse(BaseModel):

    model: str
    id_institution: int
    forecast_origin: datetime
    planning_quantile: str
    capacity_assumption: str
    forecast_type: str

    summary: CapacitySummary
    forecast: list[ForecastHour]
