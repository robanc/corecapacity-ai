# CoreCapacity AI

## Intelligent Network Traffic Forecasting and Capacity Planning

Machine Learning Zoomcamp 2026 Capstone Project

### Problem Description

Network operators need to anticipate future traffic demand
to ensure sufficient infrastructure capacity while minimizing
unnecessary expansion costs.

CoreCapacity AI applies machine learning and time-series
forecasting to historical network traffic measurements to
predict future demand and support capacity planning decisions.

### Objectives

- Forecast hourly network traffic for the next 24 hours.
- Compare statistical baselines and machine learning models.
- Identify potential capacity threshold violations.
- Estimate capacity headroom and expansion requirements.
- Deploy a reproducible machine learning prediction service.

### Dataset

CESNET-TimeSeries26

Real-world network traffic measurements from the CESNET3
network, aggregated at institution level.

Dataset documentation:
https://cesnet.github.io/cesnet-tszoo/

### Technology Stack

- Python 3.12
- uv
- Pandas and NumPy
- Scikit-learn
- XGBoost
- FastAPI
- Streamlit
- Docker
- Kubernetes

### Project Status

Under development.

### Author

Rolando Bancod

### Disclaimer

Capacity thresholds and provisioned bandwidth may be
configurable planning assumptions rather than actual
physical network capacity measurements.
