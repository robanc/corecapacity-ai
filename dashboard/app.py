"""CoreCapacity AI interactive network planning dashboard."""

from datetime import datetime, time, timezone
from pathlib import Path
import json
import sys

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from dashboard.api_client import APIClient
from dashboard.historical_view import render_historical_comparison


st.set_page_config(
    page_title="CoreCapacity AI",
    page_icon="📡",
    layout="wide",
    initial_sidebar_state="expanded"
)

COLORS = {
    "point": "#2563EB",
    "planning": "#8B5CF6",
    "normal": "#16A34A",
    "warning": "#D97706",
    "critical": "#DC2626",
    "capacity": "#64748B"
}


def round_numeric(frame, decimals=2):

    result = frame.copy()

    numeric_columns = result.select_dtypes(
        include="number"
    ).columns

    result[numeric_columns] = (
        result[numeric_columns].round(decimals)
    )

    return result


client = APIClient()


@st.cache_data(ttl=300, show_spinner=False)
def load_metadata():

    return (
        client.health(),
        client.institutions(),
        client.model()
    )


st.title("📡 CoreCapacity AI")

st.caption(
    "Intelligent Network Traffic Forecasting "
    "and Capacity Planning"
)

try:

    health, institutions, model = load_metadata()

except RuntimeError as exc:

    st.error(str(exc))

    st.info(
        "Start the FastAPI server on port 8000 "
        "before launching the dashboard."
    )

    st.stop()


# --------------------------------------------------
# Sidebar configuration
# --------------------------------------------------

st.sidebar.header("Forecast configuration")

st.sidebar.success("API connected")

institution_map = {
    item["id_institution"]: item
    for item in institutions["institutions"]
}

institution_ids = sorted(institution_map)

institution = st.sidebar.selectbox(
    "Network institution",
    options=institution_ids,
    index=institution_ids.index(2),
    format_func=lambda value: f"Institution {value}"
)

bounds = institution_map[institution]

earliest = pd.Timestamp(bounds["earliest_origin"])
latest = pd.Timestamp(bounds["latest_origin"])

default_origin = pd.Timestamp(
    "2026-02-01T11:00:00Z"
)

default_origin = max(
    earliest,
    min(default_origin, latest)
)

forecast_date = st.sidebar.date_input(
    "Forecast origin date (UTC)",
    value=default_origin.date(),
    min_value=earliest.date(),
    max_value=latest.date()
)

forecast_hour = st.sidebar.selectbox(
    "Forecast origin hour (UTC)",
    options=list(range(24)),
    index=default_origin.hour,
    format_func=lambda hour: f"{hour:02d}:00"
)

origin = datetime.combine(
    forecast_date,
    time(hour=forecast_hour),
    tzinfo=timezone.utc
)

capacity = st.sidebar.number_input(
    "Provisioned capacity (Mbps)",
    min_value=1.0,
    max_value=1000000.0,
    value=250.0,
    step=25.0
)

quantile = st.sidebar.radio(
    "Planning safety margin",
    options=["p80", "p90", "p95"],
    index=1,
    format_func=str.upper,
    help=(
        "Institution-specific empirical residual "
        "quantiles calculated on validation data."
    )
)

st.sidebar.caption(
    "Warning threshold: 70%  \n"
    "Critical threshold: 85%"
)

generate = st.sidebar.button(
    "Generate forecast",
    type="primary",
    width="stretch"
)

st.sidebar.divider()

st.sidebar.caption(
    f"Available origins (UTC):  \n"
    f"{earliest:%Y-%m-%d %H:%M} to  \n"
    f"{latest:%Y-%m-%d %H:%M}"
)

st.sidebar.caption(
    "Historical CESNET demonstration. "
    "Provisioned capacity is user-defined."
)

payload = {
    "id_institution": institution,
    "forecast_origin": origin.isoformat(),
    "capacity_mbps": capacity,
    "planning_quantile": quantile
}


# --------------------------------------------------
# Generate and retain forecast
# --------------------------------------------------

if "forecast_result" not in st.session_state or generate:

    if not earliest <= pd.Timestamp(origin) <= latest:

        st.error(
            "The selected origin is outside the "
            "available historical range."
        )

        st.stop()

    try:

        with st.spinner("Generating 24-hour forecast..."):

            result = client.forecast(payload)

            st.session_state["forecast_result"] = result
            st.session_state["forecast_payload"] = payload

    except RuntimeError as exc:

        st.error(str(exc))

        st.stop()


result = st.session_state["forecast_result"]
active_payload = st.session_state["forecast_payload"]

if payload != active_payload:

    st.info(
        "Configuration changed. Select Generate forecast "
        "to apply the new settings."
    )

summary = result["summary"]

df = pd.DataFrame(result["forecast"])

df["timestamp"] = pd.to_datetime(
    df["timestamp"],
    utc=True
)

active_capacity = summary["capacity_mbps"]
active_quantile = result["planning_quantile"].upper()

status = summary["overall_status"]

st.subheader(
    f"Institution {result['id_institution']} — "
    f"24-hour capacity outlook"
)

st.caption(
    f"Forecast origin: {result['forecast_origin']} | "
    f"Capacity: {active_capacity:,.0f} Mbps | "
    f"Planning margin: {active_quantile}"
)


# --------------------------------------------------
# Capacity summary
# --------------------------------------------------

c1, c2, c3, c4 = st.columns(4)

c1.metric(
    "Peak point forecast",
    f"{summary['peak_point_forecast_mbps']:,.2f} Mbps"
)

c2.metric(
    "Peak planning demand",
    f"{summary['peak_planning_forecast_mbps']:,.2f} Mbps"
)

c3.metric(
    "Peak utilization",
    f"{summary['peak_planning_utilization_pct']:.2f}%"
)

c4.metric(
    "Recommended capacity",
    f"{summary['recommended_capacity_mbps']:,} Mbps"
)

message = (
    f"{status.upper()} — "
    f"{summary['recommendation']}"
)

if status == "critical":
    st.error(message)

elif status == "warning":
    st.warning(message)

else:
    st.success(message)

c1, c2, c3, c4 = st.columns(4)

c1.metric(
    "Additional capacity",
    f"{summary['additional_capacity_mbps']:,.0f} Mbps"
)

c2.metric(
    "Normal hours",
    summary["normal_hours"]
)

c3.metric(
    "Warning hours",
    summary["warning_hours"]
)

c4.metric(
    "Critical hours",
    summary["critical_hours"]
)


# --------------------------------------------------
# Dashboard tabs
# --------------------------------------------------

forecast_tab, risk_tab, quality_tab, model_tab, history_tab = st.tabs([
    "Traffic forecast",
    "Capacity risk",
    "Data quality",
    "Model performance",
    "Historical comparison"
])


with forecast_tab:

    st.subheader("Hourly network traffic forecast")

    fig = go.Figure()

    fig.add_trace(go.Scatter(
        x=df["timestamp"],
        y=df["point_forecast_mbps"],
        mode="lines+markers",
        name="Point forecast",
        line=dict(
            color=COLORS["point"],
            width=3
        )
    ))

    fig.add_trace(go.Scatter(
        x=df["timestamp"],
        y=df["planning_forecast_mbps"],
        mode="lines+markers",
        name=f"{active_quantile} planning demand",
        line=dict(
            color=COLORS["planning"],
            width=3
        ),
        fill="tonexty",
        fillcolor="rgba(139,92,246,0.10)"
    ))

    for ratio, name, color in [
        (1.0, "Provisioned capacity", COLORS["capacity"]),
        (0.7, "Warning threshold", COLORS["warning"]),
        (0.85, "Critical threshold", COLORS["critical"])
    ]:

        fig.add_hline(
            y=active_capacity * ratio,
            line_dash="dash",
            line_color=color,
            annotation_text=name,
            annotation_position="top left"
        )

    fig.update_layout(
        height=470,
        xaxis_title="Forecast time (UTC)",
        yaxis_title="Hourly average throughput (Mbps)",
        hovermode="x unified",
        legend=dict(
            orientation="h",
            y=-0.22
        ),
        margin=dict(l=30, r=30, t=30, b=80)
    )

    fig.update_yaxes(rangemode="tozero")

    st.plotly_chart(
        fig,
        width="stretch"
    )

    st.caption(
        "The shaded area represents an additive planning "
        "margin, not a two-sided prediction interval."
    )

    st.subheader("Hourly forecast details")

    display_columns = [
        "timestamp",
        "horizon",
        "point_forecast_mbps",
        "safety_margin_mbps",
        "planning_forecast_mbps",
        "planning_utilization_pct",
        "capacity_status"
    ]

    st.dataframe(
        round_numeric(df[display_columns]),
        width="stretch",
        hide_index=True
    )

    c1, c2 = st.columns(2)

    c1.download_button(
        "Download forecast CSV",
        data=df.to_csv(index=False),
        file_name="corecapacity_forecast.csv",
        mime="text/csv"
    )

    c2.download_button(
        "Download complete JSON",
        data=json.dumps(result, indent=2),
        file_name="corecapacity_forecast.json",
        mime="application/json"
    )


with risk_tab:

    st.subheader("Hourly capacity utilization")

    bar_colors = [
        COLORS[value]
        for value in df["capacity_status"]
    ]

    fig = go.Figure(go.Bar(
        x=df["timestamp"],
        y=df["planning_utilization_pct"],
        marker_color=bar_colors,
        name="Planning utilization"
    ))

    for threshold, color in [
        (70, COLORS["warning"]),
        (85, COLORS["critical"]),
        (100, COLORS["capacity"])
    ]:

        fig.add_hline(
            y=threshold,
            line_dash="dash",
            line_color=color,
            annotation_text=f"{threshold}%"
        )

    fig.update_layout(
        height=420,
        xaxis_title="Forecast time (UTC)",
        yaxis_title="Capacity utilization (%)",
        margin=dict(l=30, r=30, t=30, b=30)
    )

    st.plotly_chart(
        fig,
        width="stretch"
    )

    st.subheader("Capacity expansion assessment")

    c1, c2, c3 = st.columns(3)

    c1.metric(
        "Assumed capacity",
        f"{active_capacity:,.0f} Mbps"
    )

    c2.metric(
        "Recommended capacity",
        f"{summary['recommended_capacity_mbps']:,} Mbps"
    )

    c3.metric(
        "Over-capacity hours",
        summary["over_capacity_hours"]
    )

    st.write(
        "Peak planning demand occurs at:",
        summary["peak_planning_timestamp"]
    )

    st.caption(
        "Recommended capacity is the peak planning "
        "demand divided by the 70% target utilization, "
        "rounded upward to the nearest Mbps."
    )

    st.dataframe(
        round_numeric(df[[
            "timestamp",
            "planning_utilization_pct",
            "available_headroom_mbps",
            "recommended_capacity_mbps",
            "capacity_status"
        ]]),
        width="stretch",
        hide_index=True
    )


with quality_tab:

    st.subheader("Historical input data quality")

    coverage_24 = float(
        df["history_coverage_24_pct"].iloc[0]
    )

    coverage_168 = float(
        df["history_coverage_168_pct"].iloc[0]
    )

    c1, c2 = st.columns(2)

    c1.metric(
        "Previous 24-hour coverage",
        f"{coverage_24:.2f}%"
    )

    c2.metric(
        "Previous 168-hour coverage",
        f"{coverage_168:.2f}%"
    )

    st.progress(
        coverage_24 / 100,
        text="24-hour historical availability"
    )

    st.progress(
        coverage_168 / 100,
        text="168-hour historical availability"
    )

    if min(coverage_24, coverage_168) < 75:

        st.warning(
            "Historical coverage is below 75%. "
            "Interpret this forecast with additional caution."
        )

    elif min(coverage_24, coverage_168) < 95:

        st.info(
            "Some historical measurements are missing."
        )

    else:

        st.success(
            "Recent historical measurement coverage is high."
        )

    st.markdown(
        """
        **Data handling**

        - Missing observations are not replaced with zero.
        - Features use observations available at or before
          the forecast origin.
        - The model requires 336 hourly historical slots.
        - High historical coverage does not guarantee
          forecast accuracy.
        """
    )


with model_tab:

    st.subheader("Model performance and limitations")

    c1, c2, c3 = st.columns(3)

    metrics = model["validation_metrics"]

    c1.metric(
        "Validation WAPE",
        f"{metrics['wape_pct']:.2f}%"
    )

    c2.metric(
        "Validation MAE",
        f"{metrics['mae_mbps']:.2f} Mbps"
    )

    c3.metric(
        "Validation RMSE",
        f"{metrics['rmse_mbps']:.2f} Mbps"
    )

    test_metadata_path = (
        ROOT / "reports/metrics/test_metadata.json"
    )

    if test_metadata_path.exists():

        with test_metadata_path.open() as f:
            test_metrics = json.load(f)

        st.markdown("**Held-out test performance**")

        c1, c2, c3 = st.columns(3)

        c1.metric(
            "Test WAPE",
            f"{test_metrics['selected_model_wape_pct']:.2f}%"
        )

        c2.metric(
            "Improvement over daily naive",
            f"{test_metrics['baseline_improvement_pct']:.2f}%"
        )

        c3.metric(
            "P90 empirical test coverage",
            f"{test_metrics['p90_test_coverage_pct']:.2f}%"
        )

    st.markdown("**Selected model configuration**")

    st.json({
        "model": model["model_name"],
        "features": model["feature_count"],
        "forecast_horizon_hours":
            model["forecast_horizon_hours"],
        "hyperparameters": model["tuned_parameters"],
        "calibration": model["calibration_method"]
    })

    st.markdown(
        """
        **Important limitations**

        - CESNET measurements represent a research
          and education network, not a commercial 5G core.
        - Predictions represent hourly average throughput,
          not instantaneous traffic peaks.
        - Actual installed network capacity is unavailable.
        - Planning margins are empirical estimates,
          not guaranteed coverage levels.
        - High-demand traffic bursts remain difficult
          to predict.
        - Historical demonstration only; no live network
          telemetry is connected.
        """
    )


with history_tab:

    render_historical_comparison(
        client,
        active_payload
    )


st.divider()

st.caption(
    "CoreCapacity AI | ML Zoomcamp Capstone | "
    "Rolando Bancod | CESNET-TimeSeries26"
)
