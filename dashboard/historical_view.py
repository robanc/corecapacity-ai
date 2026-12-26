"""Historical forecast comparison dashboard."""

import json

import pandas as pd
import plotly.graph_objects as go
import streamlit as st


def format_metric(value, suffix=""):

    if value is None or pd.isna(value):
        return "N/A"

    return f"{value:,.2f}{suffix}"


def render_historical_comparison(client, payload):

    st.subheader("Historical forecast evaluation")

    st.caption(
        "Retrospective comparison of predicted traffic "
        "against subsequently observed measurements. "
        "Actual observations are not used to generate "
        "the forecast."
    )

    payload_key = json.dumps(payload, sort_keys=True)

    if st.button(
        "Compare with actual traffic",
        type="primary",
        key="historical_compare_button"
    ):

        try:

            with st.spinner(
                "Retrieving historical observations..."
            ):

                comparison = client.historical_comparison(
                    payload
                )

                st.session_state["historical_result"] = (
                    comparison
                )

                st.session_state["historical_payload_key"] = (
                    payload_key
                )

        except RuntimeError as exc:

            st.error(str(exc))
            return

    if (
        "historical_result" not in st.session_state
        or st.session_state.get(
            "historical_payload_key"
        ) != payload_key
    ):

        st.info(
            "Select Compare with actual traffic to "
            "evaluate the currently displayed forecast."
        )

        return

    result = st.session_state["historical_result"]

    metrics = result["metrics"]

    df = pd.DataFrame(result["comparison"])

    df["timestamp"] = pd.to_datetime(
        df["timestamp"],
        utc=True
    )

    capacity = float(payload["capacity_mbps"])
    quantile = payload["planning_quantile"].upper()

    st.caption(
        f"Institution {payload['id_institution']} | "
        f"Origin: {payload['forecast_origin']} | "
        f"Capacity: {capacity:,.0f} Mbps | "
        f"Planning margin: {quantile}"
    )

    # Evaluation metrics

    c1, c2, c3, c4 = st.columns(4)

    c1.metric(
        "MAE",
        format_metric(metrics["mae_mbps"], " Mbps")
    )

    c2.metric(
        "RMSE",
        format_metric(metrics["rmse_mbps"], " Mbps")
    )

    c3.metric(
        "WAPE",
        format_metric(metrics["wape_pct"], "%")
    )

    c4.metric(
        "Planning coverage",
        format_metric(
            metrics["planning_coverage_pct"], "%"
        )
    )

    c1, c2, c3, c4 = st.columns(4)

    c1.metric(
        "Actual peak traffic",
        format_metric(
            metrics["actual_peak_mbps"], " Mbps"
        )
    )

    c2.metric(
        "Actual peak utilization",
        format_metric(
            metrics["actual_peak_utilization_pct"], "%"
        )
    )

    c3.metric(
        "Observed hours",
        f"{metrics['observed_hours']}/24"
    )

    c4.metric(
        "Actual over-capacity hours",
        metrics["actual_over_capacity_hours"]
        if metrics["actual_over_capacity_hours"] is not None
        else "N/A"
    )

    # Observation availability

    coverage = metrics["observation_coverage_pct"]

    st.progress(
        coverage / 100,
        text=f"Actual observation availability: {coverage:.2f}%"
    )

    if metrics["observed_hours"] == 0:

        st.warning(
            "No actual observations are available for "
            "this forecast period. Accuracy metrics "
            "cannot be calculated."
        )

    elif metrics["missing_hours"] > 0:

        st.warning(
            "Some actual observations are missing. "
            "Evaluation metrics use observed hours only."
        )

    else:

        st.success(
            "All 24 hourly actual observations are available."
        )

    # Actual versus predicted traffic

    st.subheader("Actual versus forecast traffic")

    fig = go.Figure()

    for column, label, color in [
        (
            "actual_mbps",
            "Actual traffic",
            "#0F172A"
        ),
        (
            "point_forecast_mbps",
            "Point forecast",
            "#2563EB"
        ),
        (
            "planning_forecast_mbps",
            f"{quantile} planning demand",
            "#8B5CF6"
        )
    ]:

        fig.add_trace(go.Scatter(
            x=df["timestamp"],
            y=df[column],
            name=label,
            mode="lines+markers",
            connectgaps=False,
            line=dict(
                color=color,
                width=3
            )
        ))

    for ratio, label, color in [
        (1.0, "Provisioned capacity", "#64748B"),
        (0.7, "Warning threshold", "#D97706"),
        (0.85, "Critical threshold", "#DC2626")
    ]:

        fig.add_hline(
            y=capacity * ratio,
            line_dash="dash",
            line_color=color,
            annotation_text=label,
            annotation_position="top left"
        )

    fig.update_layout(
        height=480,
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
        width="stretch",
        key="historical_traffic_chart"
    )

    # Forecast error analysis

    if metrics["observed_hours"] > 0:

        st.subheader("Hourly forecast error")

        observed = df[df["is_observed"]].copy()

        colors = [
            "#2563EB" if error >= 0 else "#DC2626"
            for error in observed["error_mbps"]
        ]

        error_fig = go.Figure(go.Bar(
            x=observed["timestamp"],
            y=observed["error_mbps"],
            marker_color=colors,
            name="Forecast error"
        ))

        error_fig.add_hline(
            y=0,
            line_color="#64748B"
        )

        error_fig.update_layout(
            height=320,
            xaxis_title="Forecast time (UTC)",
            yaxis_title="Forecast minus actual (Mbps)",
            margin=dict(l=30, r=30, t=30, b=30)
        )

        st.plotly_chart(
            error_fig,
            width="stretch",
            key="historical_error_chart"
        )

        st.caption(
            "Positive errors indicate overprediction. "
            "Negative errors indicate underprediction."
        )

        st.metric(
            "Forecast bias",
            format_metric(metrics["bias_pct"], "%")
        )

    # Detailed results

    st.subheader("Hourly historical comparison")

    display = df.copy()

    numeric = display.select_dtypes(
        include="number"
    ).columns

    display[numeric] = display[numeric].round(2)

    st.dataframe(
        display,
        width="stretch",
        hide_index=True
    )

    # Export results

    c1, c2 = st.columns(2)

    c1.download_button(
        "Download comparison CSV",
        data=df.to_csv(index=False),
        file_name="corecapacity_historical_comparison.csv",
        mime="text/csv",
        key="historical_csv"
    )

    c2.download_button(
        "Download comparison JSON",
        data=json.dumps(result, indent=2),
        file_name="corecapacity_historical_comparison.json",
        mime="application/json",
        key="historical_json"
    )

    st.caption(
        "These metrics describe the selected historical "
        "period only. Planning coverage is empirical "
        "and does not guarantee future performance."
    )
