# CoreCapacity AI

## Intelligent Network Traffic Forecasting and Capacity Planning

**Machine Learning Zoomcamp 2026 — Capstone Project**

**Author:** Rolando Bancod

![Python](https://img.shields.io/badge/Python-3.12-blue)
![XGBoost](https://img.shields.io/badge/ML-XGBoost-orange)
![FastAPI](https://img.shields.io/badge/API-FastAPI-green)
![Streamlit](https://img.shields.io/badge/Dashboard-Streamlit-red)
![Docker](https://img.shields.io/badge/Deployment-Docker-blue)
![Kubernetes](https://img.shields.io/badge/Kubernetes-kind-blue)
![Tests](https://img.shields.io/badge/Tests-72%20Passed-green)
![License](https://img.shields.io/badge/License-MIT-green)

---

## Table of Contents

- [1. Project Overview](#1-project-overview)
  - [1.1 Application Preview](#11-application-preview)
  - [1.2 Key Project Results](#12-key-project-results)
  - [1.3 Key Capabilities](#13-key-capabilities)
- [2. Problem Description](#2-problem-description)
  - [2.1 Background and business problem](#21-background-and-business-problem)
  - [2.2 Problem definition](#22-problem-definition)
  - [2.3 Objectives and intended users](#23-objectives-and-intended-users)
  - [2.4 End-to-end architecture](#24-end-to-end-architecture)
  - [2.5 Business value and scope](#25-business-value-and-scope)
- [3. Exploratory Data Analysis](#3-exploratory-data-analysis)
  - [3.1 Dataset and acquisition](#31-dataset-and-acquisition)
  - [3.2 Data preparation and cleaning](#32-data-preparation-and-cleaning)
  - [3.3 Missing observations and data quality](#33-missing-observations-and-data-quality)
  - [3.4 Target distribution and outliers](#34-target-distribution-and-outliers)
  - [3.5 Traffic patterns and seasonality](#35-traffic-patterns-and-seasonality)
  - [3.6 Autocorrelation and feature relationships](#36-autocorrelation-and-feature-relationships)
  - [3.7 Leakage-safe feature engineering](#37-leakage-safe-feature-engineering)
  - [3.8 Feature importance](#38-feature-importance)
  - [3.9 EDA conclusions](#39-eda-conclusions)
- [4. Model Training](#4-model-training)
  - [4.1 Experimental methodology](#41-experimental-methodology)
  - [4.2 Chronological splitting and leakage prevention](#42-chronological-splitting-and-leakage-prevention)
  - [4.3 Baseline forecasts](#43-baseline-forecasts)
  - [4.4 Candidate models and preprocessing](#44-candidate-models-and-preprocessing)
  - [4.5 Evaluation metrics](#45-evaluation-metrics)
  - [4.6 Initial model comparison](#46-initial-model-comparison)
  - [4.7 Hyperparameter tuning](#47-hyperparameter-tuning)
  - [4.8 Planning margin calibration](#48-planning-margin-calibration)
  - [4.9 Held-out test evaluation](#49-held-out-test-evaluation)
  - [4.10 Performance by institution and forecast horizon](#410-performance-by-institution-and-forecast-horizon)
  - [4.11 High-traffic risk and planning coverage](#411-high-traffic-risk-and-planning-coverage)
  - [4.12 Model training conclusions](#412-model-training-conclusions)
- [5. Exporting Notebook to Script](#5-exporting-notebook-to-script)
  - [5.1 Notebooks and executable workflow](#51-notebooks-and-executable-workflow)
  - [5.2 Model training and serialization](#52-model-training-and-serialization)
  - [5.3 Runtime artifacts](#53-runtime-artifacts)
  - [5.4 Standalone prediction](#54-standalone-prediction)
- [6. Reproducibility](#6-reproducibility)
  - [6.1 Quick Start](#61-quick-start)
  - [6.2 Execution paths](#62-execution-paths)
  - [6.3 Prerequisites and dataset acquisition](#63-prerequisites-and-dataset-acquisition)
  - [6.4 Automated full reproduction](#64-automated-full-reproduction)
  - [6.5 Notebook reproduction](#65-notebook-reproduction)
  - [6.6 Pretrained runtime artifacts](#66-pretrained-runtime-artifacts)
  - [6.7 Runtime integrity verification](#67-runtime-integrity-verification)
  - [6.8 Independent reproduction results](#68-independent-reproduction-results)
- [7. Model Deployment](#7-model-deployment)
  - [7.1 Application architecture](#71-application-architecture)
  - [7.2 Run the native API](#72-run-the-native-api)
  - [7.3 REST API endpoints](#73-rest-api-endpoints)
  - [7.4 Forecast request and response](#74-forecast-request-and-response)
  - [7.5 Capacity planning logic](#75-capacity-planning-logic)
  - [7.6 Run the native dashboard](#76-run-the-native-dashboard)
  - [7.7 Historical comparison and future forecasts](#77-historical-comparison-and-future-forecasts)
  - [7.8 Deployment evidence](#78-deployment-evidence)
- [8. Dependency and Environment Management](#8-dependency-and-environment-management)
  - [8.1 Python and dependency files](#81-python-and-dependency-files)
  - [8.2 Create and install the virtual environment](#82-create-and-install-the-virtual-environment)
  - [8.3 Verify the environment](#83-verify-the-environment)
  - [8.4 Runtime dependency isolation](#84-runtime-dependency-isolation)
- [9. Containerization](#9-containerization)
  - [9.1 Container architecture](#91-container-architecture)
  - [9.2 Dockerfiles and runtime dependencies](#92-dockerfiles-and-runtime-dependencies)
  - [9.3 Docker Compose orchestration](#93-docker-compose-orchestration)
  - [9.4 Build and run](#94-build-and-run)
  - [9.5 Deployment validation](#95-deployment-validation)
  - [9.6 Cleanup](#96-cleanup)
- [10. Cloud Deployment - Local Kubernetes](#10-cloud-deployment---local-kubernetes)
  - [10.1 Deployment approach](#101-deployment-approach)
  - [10.2 Kubernetes architecture](#102-kubernetes-architecture)
  - [10.3 Deployment manifests](#103-deployment-manifests)
  - [10.4 Prerequisites and cluster creation](#104-prerequisites-and-cluster-creation)
  - [10.5 Load images and deploy](#105-load-images-and-deploy)
  - [10.6 Access the application](#106-access-the-application)
  - [10.7 Deployment verification](#107-deployment-verification)
  - [10.8 Demonstration screenshots](#108-demonstration-screenshots)
  - [10.9 Cleanup and cost control](#109-cleanup-and-cost-control)
- [11. Testing and Validation](#11-testing-and-validation)
  - [11.1 Automated regression tests](#111-automated-regression-tests)
  - [11.2 Deployment validation](#112-deployment-validation)
  - [11.3 Reproduction and artifact integrity](#113-reproduction-and-artifact-integrity)
  - [11.4 Supporting verification evidence](#114-supporting-verification-evidence)
- [12. Project Structure](#12-project-structure)
- [13. Limitations and Future Improvements](#13-limitations-and-future-improvements)
  - [13.1 Dataset and operational assumptions](#131-dataset-and-operational-assumptions)
  - [13.2 Forecast accuracy and uncertainty](#132-forecast-accuracy-and-uncertainty)
  - [13.3 Deployment and reproducibility limitations](#133-deployment-and-reproducibility-limitations)
  - [13.4 Future improvements](#134-future-improvements)
- [14. References and Acknowledgments](#14-references-and-acknowledgments)
  - [14.1 Dataset attribution](#141-dataset-attribution)
  - [14.2 Course and technical references](#142-course-and-technical-references)
- [15. Author and License](#15-author-and-license)

## 1. Project Overview

CoreCapacity AI is an end-to-end machine learning system for network traffic forecasting and capacity planning.

The system uses historical network traffic measurements to forecast hourly throughput for the next 24 hours, identify potential capacity threshold violations, and estimate infrastructure capacity requirements.

It combines time-series feature engineering, supervised machine learning, empirical planning margin calibration, REST API deployment, and an interactive dashboard.

The project is inspired by real-world network engineering and capacity planning challenges, where operators must balance infrastructure investment, service reliability, traffic growth, and operational risk.

The implementation uses real-world institution-level traffic measurements from the CESNET-TimeSeries26 dataset.

> **Project status:** Implementation, model evaluation, Docker deployment, and local Kubernetes deployment have been completed and functionally validated. Known limitations are documented in this README and the supporting verification reports.

### 1.1 Application Preview

![CoreCapacity AI Dashboard](reports/evidence/kubernetes/screenshots/03-historical-forecast.png)

*Interactive 24-hour traffic forecasting dashboard running in a local Kubernetes environment.*

![Capacity Risk Assessment](reports/evidence/kubernetes/screenshots/04-historical-capacity-risk.png)

*Capacity utilization assessment, planning demand, and recommended infrastructure capacity.*

### 1.2 Key Project Results

| Metric | Result |
|---|---:|
| Forecast horizon | 24 hours |
| Supported institutions | 10 |
| Prepared institution-hour records | 239,020 |
| Observed traffic records | 234,501 |
| Original model features | 36 |
| Transformed model features | 45 |
| Seasonal and persistence baselines | 3 |
| Initial ML configurations | 6 |
| Hyperparameter tuning trials | 24 |
| Selected model | Tuned XGBoost |
| Validation WAPE | 25.284% |
| Held-out test WAPE | 31.116% |
| Daily naive test WAPE | 38.928% |
| Relative test WAPE improvement | 20.068% |
| P90 empirical test planning coverage | 86.493% |
| Automated regression tests | 72 passed |
| Analysis and evaluation figures | 22 |
| Kubernetes deployment screenshots | 12 |

The selected model reduces held-out test WAPE by approximately 20.07% relative to the daily naive baseline.

Model comparisons use common evaluation observations to ensure consistent comparisons.

Planning coverage is empirical and does not guarantee future coverage or service availability.

### 1.3 Key Capabilities

- Forecast hourly network traffic for the next 24 hours.
- Support ten institutions with a shared forecasting model.
- Generate point forecasts and configurable planning estimates.
- Assess capacity utilization and available headroom.
- Classify capacity risk as normal, warning, or critical.
- Estimate recommended and additional capacity.
- Compare historical forecasts against observed traffic.
- Report historical prediction errors and planning coverage.
- Identify missing observations and historical data coverage.
- Export forecast comparison results in CSV and JSON formats.
- Expose forecasting functionality through a REST API.
- Support reproducible Docker and local Kubernetes deployment.

## 2. Problem Description

### 2.1 Background and business problem

Network operators must anticipate traffic demand to maintain sufficient capacity while avoiding unnecessary infrastructure investment. Reactive expansion can leave insufficient headroom during periods of high demand, while excessive provisioning increases costs.

CoreCapacity AI addresses short-term demand forecasting and capacity assessment using historical network traffic. It is a decision-support prototype inspired by telecommunications network engineering and capacity planning.

### 2.2 Problem definition

Given an institution, a forecast origin, historical hourly traffic, an assumed provisioned capacity in Mbps, and a planning quantile, predict the next 24 hourly average throughput values and assess potential capacity risks.

The forecasting task is supervised regression with time-dependent features. The capacity planning task applies configurable business rules to the predicted demand and empirical safety margins.

### 2.3 Objectives and intended users

- Forecast hourly throughput for the next 24 hours across ten institutions.
- Compare seasonal baselines, linear regression and tree-based models.
- Evaluate forecast accuracy using chronological validation and held-out test data.
- Estimate conservative planning demand using institution-specific residual margins.
- Identify utilization risks, available headroom and potential expansion requirements.
- Provide reproducible inference through a CLI, REST API and interactive dashboard.

Potential users include network capacity planners, design engineers, network operations teams and infrastructure analysts. The application supports scenario analysis rather than automatic infrastructure changes.

### 2.4 End-to-end architecture

```mermaid
flowchart TD
    A[CESNET-TimeSeries26] --> B[Dataset acquisition and checksum verification]
    B --> C[Data preparation and chronological partitions]
    C --> D[Exploratory data analysis]
    C --> E[Leakage-safe feature engineering]
    E --> F[Baseline and ML experiments]
    F --> G[Validation-based hyperparameter tuning]
    G --> H[Selected XGBoost model]
    H --> I[Validation residual calibration]
    H --> J[Held-out test evaluation]
    I --> J
    H --> K[Runtime artifacts]
    I --> K
    C --> K
    K --> L[FastAPI forecasting service]
    L --> M[Streamlit dashboard]
    M --> N[Capacity planning decision support]
```

The training workflow is separated from runtime inference. The deployed API loads the frozen model, calibration margins and prepared historical traffic rather than retraining on each request.

### 2.5 Business value and scope

The system helps users explore whether assumed capacity is sufficient for forecast demand, identify hours requiring additional review and compare planning scenarios. It does not quantify actual financial savings or guarantee service reliability.

The dataset represents a research and education network, not a commercial 5G core. Throughput is an hourly average, not instantaneous peak bandwidth. Provisioned capacity is supplied by the user, not measured from the dataset. Operational decisions require additional engineering validation.

## 3. Exploratory Data Analysis

### 3.1 Dataset and acquisition

The project uses CESNET-TimeSeries26, a multi-year dataset of real-world network traffic from the CESNET3 network. The selected distribution contains institution-level measurements aggregated at one-hour intervals.

- [Dataset documentation](https://cesnet.github.io/cesnet-tszoo/cesnet_timeseries26/)
- [Original dataset record](https://zenodo.org/records/21945629)
- [HDF5 distribution](https://zenodo.org/records/23283552)
- [Dataset attribution and licensing](DATA_LICENSE.md)

The original dataset is not committed to Git. The acquisition script uses the CESNET dataset library with automatic download-source selection. The reproduction pipeline verifies the downloaded HDF5 file against the SHA256 checksum in [config/config.yaml](config/config.yaml).

```bash
uv run --locked python -m src.ingest
```

Run this command after installing the project dependencies, as described in Section 8. The full reproduction script performs acquisition and integrity verification automatically.

### 3.2 Data preparation and cleaning

The selected dataset spans October 2023 through June 2026. Ten institutions are selected using training-period information and a minimum training coverage threshold of 95%.

| Dataset characteristic | Value |
|---|---:|
| Selected institutions | 10 |
| Prepared institution-hour records | 239,020 |
| Observed traffic records | 234,501 |
| Missing observations | 4,519 |
| Missing observations (%) | 1.89% |
| Duplicate institution-hour records | 0 |

The preparation workflow establishes a regular hourly UTC timeline for each institution and preserves missing measurements rather than replacing them with zero traffic. The target is throughput in Gbps; model evaluation and capacity planning are expressed in Mbps.

| Institution ID | Training mean throughput (Mbps) |
|---|---:|
| 2 | 246.48 |
| 0 | 143.04 |
| 49 | 119.46 |
| 1 | 107.15 |
| 48 | 102.62 |
| 3 | 48.33 |
| 61 | 42.74 |
| 53 | 37.61 |
| 50 | 31.63 |
| 57 | 27.93 |

All selected institutions have approximately 99.988% training coverage. See [selected institutions](reports/selected_institutions.csv) and [institution profiles](reports/institution_profiles.csv).

### 3.3 Missing observations and data quality

| Chronological partition | Observed coverage |
|---|---:|
| Training | 99.99% |
| Validation | 99.53% |
| Test | 87.93% |

![Data coverage](reports/figures/data_coverage.png)

Documented infrastructure-wide collection gaps likely explain much of the missing test data. Missing measurements are not evidence of zero demand or confirmed network outages. Evaluation excludes missing target observations, and historical comparisons explicitly identify unavailable actuals.

See [collection gaps](reports/dataset_outages.csv) and [EDA findings](reports/eda_findings.md).

### 3.4 Target distribution and outliers

Training throughput is strongly right-skewed.

| Statistic | Throughput |
|---|---:|
| Mean | 90.70 Mbps |
| Median | 60.08 Mbps |
| P95 | 258.64 Mbps |
| P99 | 449.31 Mbps |
| Maximum | 25.91 Gbps |

![Target distribution](reports/figures/target_distribution.png)

Institution 49 contains an extreme traffic observation and relatively weak seasonal autocorrelation. The extreme observation is retained rather than removed without evidence of measurement error. Raw and logarithmic target transformations are evaluated to assess their effect on forecast performance.

### 3.5 Traffic patterns and seasonality

![Hourly seasonality](reports/figures/hourly_seasonality.png)

![Weekly seasonality](reports/figures/weekly_seasonality.png)

Daily and weekly patterns are evident, with reduced weekend traffic for many institutions. Institution 2 exhibits relatively sustained demand throughout the week. The differences across institutions motivate a shared model with institution-specific inputs.

![Institution traffic](reports/figures/institution_traffic.png)

### 3.6 Autocorrelation and feature relationships

![Lag correlation](reports/figures/lag_correlation.png)

Several institutions exhibit strong correlations at 24-hour and 168-hour lags, supporting daily and weekly seasonal baselines and historical lag features.

![Feature correlation](reports/figures/feature_correlation.png)

Packet count and throughput have an approximate correlation of 0.98, while flow count and throughput have an approximate correlation of 0.55. Contemporaneous future packet and flow counts are unavailable at forecast time and are therefore excluded as future predictors. Only origin-time packet and flow information is used.

### 3.7 Leakage-safe feature engineering

The model uses 36 original predictors, expanded to 45 transformed features by institution encoding.

| Feature group | Description |
|---|---|
| Institution | Institution identifier |
| Target-relative lags | 24, 48, 72, 168 and 336 hours |
| Calendar | Hour, weekday, month, weekend and cyclical encodings |
| Forecast horizon | Hour 1 through 24 |
| Origin measurements | Traffic, log-transformed packet and flow counts |
| Origin-relative lags | 1, 6, 12, 24, 48 and 168 hours |
| Rolling statistics | Mean, standard deviation, maximum and coverage over 24, 48 and 168 hours |

Historical features use information available at or before the forecast origin. Target-relative lags are at least 24 hours, so they do not require future observations for the 24-hour horizon. Calendar features are known in advance and reflect Europe/Prague local time, while timestamps remain UTC.

The data is partitioned chronologically into 70% training, 15% validation and 15% testing. Institution selection uses training information; model selection and calibration use validation data. The test partition is reserved for final evaluation.

See [feature engineering implementation](src/features.py) and [model metadata](reports/metrics/model_metadata.json).

### 3.8 Feature importance

Two complementary methods are applied to the selected XGBoost model: grouped total split gain and permutation importance on the common validation subset of 35,160 observations.

#### XGBoost gain importance

![XGBoost gain importance](reports/figures/feature_importance_gain.png)

| Feature | Share of total gain |
|---|---:|
| lag_24 | 57.310% |
| lag_168 | 16.655% |
| rolling_mean_24 | 8.118% |
| lag_48 | 3.285% |
| lag_336 | 2.139% |

The three leading features account for approximately 82.08% of total gain. Gain is measured against the model's training objective on the transformed target.

#### Validation permutation importance

![Permutation importance](reports/figures/feature_importance_permutation.png)

| Feature | Mean WAPE increase (percentage points) |
|---|---:|
| rolling_mean_24 | 12.085 |
| lag_24 | 6.276 |
| hour | 3.338 |
| lag_48 | 2.152 |
| lag_168 | 2.143 |

Each original feature is shuffled five times using random seed 42. Permuting the 24-hour rolling mean increases validation WAPE from 25.284% to 37.369%. The analysis uses validation data only and does not modify the trained model.

The two methods measure different properties: training split gain and validation prediction sensitivity. Correlated features and global shuffling across institutions and time can influence the results. Neither method establishes causality or proves that low-ranked features can safely be removed.

Supporting evidence: [gain results](reports/metrics/feature_importance_gain.csv), [permutation results](reports/metrics/feature_importance_permutation.csv), [importance metadata](reports/metrics/feature_importance_metadata.json) and [implementation](src/feature_importance.py).

### 3.9 EDA conclusions

The analysis supports seasonal baselines, institution and calendar features, historical lag and rolling statistics, and comparison of raw and logarithmic targets. Missing observations and extreme traffic values require explicit treatment, while high-demand forecast errors motivate conservative planning margins.

The complete analysis is available in [01_eda.ipynb](notebooks/01_eda.ipynb), with model-specific feature importance in [02_model_training.ipynb](notebooks/02_model_training.ipynb). Additional plots and reports are available in [reports/figures](reports/figures/) and [reports](reports/).

---

## 4. Model Training

### 4.1 Experimental methodology

The objective is to predict hourly average network throughput for the next 24 hours using information available at the forecast origin. A shared model supports ten institutions, with institution-specific, calendar, lag and rolling-window features.

The experimental workflow uses chronological partitions rather than random splitting. Model selection and tuning use validation data; the held-out test set is reserved for final evaluation.

### 4.2 Chronological splitting and leakage prevention

| Partition | Proportion | Prepared hourly records | Feature rows | Observed feature targets |
|---|---:|---:|---:|---:|
| Training | 70% | 167,310 | 163,920 | 163,900 |
| Validation | 15% | 35,850 | 35,760 | 35,590 |
| Test | 15% | 35,860 | 35,760 | 31,431 |

Forecasts are evaluated in non-overlapping 24-hour blocks. Historical features are constructed using only measurements available at or before each forecast origin. Target-relative lags start at 24 hours so that even the final forecast horizon does not require future observations. Missing targets are excluded from supervised training and scoring rather than replaced with zeros.

The initial model experiments and tuning use 35,160 common validation observations for fair comparison with the baselines. Institution selection uses training-period statistics.

See [feature engineering](src/features.py), [configuration](config/config.yaml) and [model metadata](reports/metrics/model_metadata.json).

### 4.3 Baseline forecasts

Three reference methods establish the performance of simple forecasting strategies:

- Persistence: use the latest available observation at the forecast origin.
- Daily naive: use traffic at the corresponding hour one day earlier.
- Weekly naive: use traffic at the corresponding hour one week earlier.

| Baseline | Validation MAE (Mbps) | RMSE (Mbps) | WAPE |
|---|---:|---:|---:|
| Daily naive | 30.549 | 64.007 | 33.577% |
| Weekly naive | 37.109 | 80.167 | 40.787% |
| Persistence | 50.030 | 76.413 | 54.990% |

Daily naive is the strongest validation baseline and serves as the primary reference for relative improvement.

Source: [baseline implementation](src/baseline.py) and [baseline metrics](reports/metrics/baseline_metrics.csv).

### 4.4 Candidate models and preprocessing

Three model families are evaluated with both raw and logarithmically transformed targets, resulting in six initial configurations:

- Ridge regression: regularized linear reference model.
- Random Forest: nonlinear bagged tree ensemble.
- XGBoost: gradient-boosted tree ensemble.

The preprocessing pipeline encodes institution identifiers as one-hot features and processes numeric features. Ridge and Random Forest use numeric imputation; XGBoost can handle missing numeric inputs directly. The 36 original predictors produce 45 transformed features.

Throughput targets are expressed in Mbps during training. Logarithmic experiments use `log1p` and reverse the transformation with `expm1` before scoring. Predictions are clipped to nonnegative throughput.

### 4.5 Evaluation metrics

For actual throughput $y_i$ and predicted throughput $\hat{y}_i$, the project reports:

- MAE: mean absolute error in Mbps.
- RMSE: root mean squared error in Mbps, emphasizing large errors.
- WAPE: weighted absolute percentage error, the primary model selection metric.

$$
\mathrm{WAPE}=100\frac{\sum_i |y_i-\hat{y}_i|}{\sum_i |y_i|}
$$

Relative WAPE improvement is calculated as `(baseline WAPE - model WAPE) / baseline WAPE * 100`.

Signed bias and high-traffic underprediction are also examined because systematic underestimation can create capacity planning risk.

### 4.6 Initial model comparison

| Model | Validation MAE (Mbps) | RMSE (Mbps) | WAPE |
|---|---:|---:|---:|
| XGBoost log | 23.365 | 45.220 | **25.681%** |
| Random Forest log | 23.743 | 46.015 | 26.097% |
| Random Forest raw | 24.292 | 47.016 | 26.700% |
| XGBoost raw | 24.577 | 46.644 | 27.013% |
| Ridge raw | 28.855 | 50.828 | 31.716% |
| Ridge log | 37.463 | 151.015 | 41.177% |

![Initial model comparison](reports/figures/model_comparison.png)

XGBoost with a logarithmic target provides the lowest initial validation WAPE, improving on daily naive by 23.516%. The log transformation is not universally beneficial, as demonstrated by Ridge.

Source: [training script](train.py) and [model comparison results](reports/metrics/model_comparison.csv).

### 4.7 Hyperparameter tuning

The initial XGBoost log model is tuned using 24 combinations of four hyperparameters. Random seed 42 is used for reproducibility.

| Parameter | Search values | Selected value |
|---|---|---:|
| n_estimators | 300, 600 | 600 |
| max_depth | 4, 6, 8 | 8 |
| learning_rate | 0.03, 0.05 | 0.03 |
| min_child_weight | 1, 5 | 5 |

![Hyperparameter tuning](reports/figures/hyperparameter_tuning.png)

| Model | Validation MAE (Mbps) | RMSE (Mbps) | WAPE |
|---|---:|---:|---:|
| Daily naive | 30.549 | 64.007 | 33.577% |
| Initial XGBoost | 23.365 | 45.220 | 25.681% |
| Tuned XGBoost | **23.004** | **44.643** | **25.284%** |

The selected model, `xgboost_log_tuned`, achieves a 24.699% relative validation WAPE improvement over daily naive.

Source: [tuning script](src/tune.py), [tuning results](reports/metrics/tuning_results.csv) and [tuning metadata](reports/metrics/tuning_metadata.json).

### 4.8 Planning margin calibration

Point forecasts alone are insufficient for conservative capacity planning. The tuned model underpredicts 97.150% of high-traffic validation observations, despite improving aggregate forecast error.

The project estimates institution-specific residual quantiles from validation data. The residual is actual throughput minus point forecast, expressed in Mbps. P80, P90 and P95 margins are added to the point forecasts to produce configurable planning estimates. P90 is the default.

![Institution planning margins](reports/figures/calibration_margins.png)

| Planning level | Validation empirical coverage | Test empirical coverage |
|---|---:|---:|
| P80 | 80.006% | 77.402% |
| P90 | 89.989% | 86.493% |
| P95 | 94.994% | 91.658% |

Coverage measures the proportion of observed targets at or below the respective planning estimate. These are empirical one-sided planning margins, not guaranteed prediction intervals. The same validation partition is used for tuning and calibration; a separate calibration partition would strengthen the methodology.

Source: [calibration script](src/calibrate.py), [calibration comparison](reports/metrics/calibration_comparison.csv) and [calibration metadata](reports/metrics/calibration_metadata.json).

### 4.9 Held-out test evaluation

The selected model and planning margins are frozen before test evaluation. The evaluated forecast blocks span February 1, 2026 at 12:00 UTC through June 30, 2026 at 11:00 UTC.

| Test availability | Rows |
|---|---:|
| Total forecast targets | 35,760 |
| Observed targets | 31,431 |
| Missing targets | 4,329 |
| Common baseline and model evaluation rows | 28,963 |

The primary comparison uses the same 28,963 observations for all models.

| Model | Test MAE (Mbps) | RMSE (Mbps) | WAPE |
|---|---:|---:|---:|
| Persistence | 53.641 | 100.761 | 48.132% |
| Weekly naive | 51.176 | 123.990 | 45.920% |
| Daily naive | 43.383 | 106.367 | 38.928% |
| Initial XGBoost | 34.425 | 85.008 | **30.890%** |
| Selected tuned XGBoost | 34.677 | **84.533** | 31.116% |

![Held-out model comparison](reports/figures/test_model_comparison.png)

The selected model reduces test WAPE by 7.812 percentage points, equivalent to a **20.068% relative improvement** over daily naive.

Although the initial XGBoost achieves slightly lower test WAPE, the tuned model is retained because it was selected on validation data. Changing the selection after inspecting test performance would compromise the held-out evaluation.

![Validation versus test](reports/figures/validation_vs_test.png)

On all 31,431 observed test targets, the tuned model achieves 31.608% WAPE and 82.999 Mbps RMSE. This supplementary evaluation is not directly comparable with baseline metrics calculated on the smaller common subset.

### 4.10 Performance by institution and forecast horizon

Aggregate metrics can hide variation across institutions and forecast horizons. The evaluation reports disaggregated results to identify heterogeneous demand patterns and forecast difficulty.

![Test performance by institution](reports/figures/test_by_institution.png)

![Test performance by horizon](reports/figures/test_by_horizon.png)

### 4.11 High-traffic risk and planning coverage

| Forecast type | Common test coverage | High-traffic underprediction |
|---|---:|---:|
| Tuned point forecast | 50.965% | 96.728% |
| P80 planning | 77.402% | 85.790% |
| P90 planning | 86.493% | 72.141% |
| P95 planning | 91.658% | 55.905% |

![Planning coverage](reports/figures/planning_coverage.png)

![High-traffic risk](reports/figures/high_traffic_risk.png)

P90 reduces high-traffic underprediction by approximately 24.59 percentage points compared with the tuned point forecast. However, it still falls 3.507 percentage points below its nominal overall coverage target on the common test subset. More conservative margins increase estimated demand and can lead to higher capacity recommendations.

Missing test observations, changing traffic patterns and extreme demand events limit the interpretation of these results. The planning estimates support engineering review rather than replacing operational measurements or service-level validation.

### 4.12 Model training conclusions

The tuned XGBoost model improves aggregate forecasting performance relative to the seasonal baseline, while residual calibration provides an explicit mechanism for managing underprediction risk. The final model is selected without test-based tuning.

The full experiment is documented in [02_model_training.ipynb](notebooks/02_model_training.ipynb). Supporting results include [test comparison](reports/metrics/test_model_comparison.csv), [test metadata](reports/metrics/test_metadata.json), [all observed targets](reports/metrics/test_all_observed.csv), [institution metrics](reports/metrics/test_by_institution.csv) and [horizon metrics](reports/metrics/test_by_horizon.csv).

---

## 5. Exporting Notebook to Script

### 5.1 Notebooks and executable workflow

The notebooks provide interactive analysis and experiment documentation, while executable Python scripts implement the repeatable training and serving workflow. Notebook generation scripts assemble the analysis from the experiment outputs rather than requiring manual copying of notebook cells.

| Component | Responsibility |
|---|---|
| [01_eda.ipynb](notebooks/01_eda.ipynb) | Dataset exploration and data quality analysis |
| [02_model_training.ipynb](notebooks/02_model_training.ipynb) | Model experiments, tuning, calibration, evaluation and importance |
| [src/ingest.py](src/ingest.py) | Dataset acquisition |
| [src/prepare.py](src/prepare.py) | Data preparation |
| [src/baseline.py](src/baseline.py) | Seasonal and persistence baselines |
| [src/features.py](src/features.py) | Leakage-safe feature engineering |
| [train.py](train.py) | Train candidate models and save the initial best pipeline |
| [src/tune.py](src/tune.py) | Tune and serialize the selected model |
| [src/calibrate.py](src/calibrate.py) | Generate institution planning margins |
| [src/evaluate.py](src/evaluate.py) | Frozen held-out test evaluation |
| [src/feature_importance.py](src/feature_importance.py) | Gain and permutation importance |
| [predict.py](predict.py) | Standalone prediction and reusable prediction interface |
| [api/main.py](api/main.py) | FastAPI web service |

### 5.2 Model training and serialization

The root training script evaluates candidate models and serializes the best initial preprocessing and estimator pipeline using Joblib. The tuning script produces the final selected pipeline. The artifact includes model identity, feature definitions, target transformation and experiment metadata.

The full training workflow is automated by `scripts/reproduce.sh`, described in Section 6. Run it in a fresh clone to avoid overwriting existing experiment artifacts.

### 5.3 Runtime artifacts

| Runtime file | Purpose |
|---|---|
| `models/tuned_best_model.joblib` | Selected trained preprocessing and estimator pipeline |
| `models/calibration.json` | Institution-specific planning margins |
| `data/processed/hourly_traffic.parquet` | Historical observations for inference and retrospective comparison |

These files are distributed through the verified runtime release rather than committed directly to Git. See [ARTIFACTS.md](ARTIFACTS.md) for download and integrity verification instructions. Joblib files should only be loaded from trusted sources.

### 5.4 Standalone prediction

After installing the Python environment and obtaining the runtime artifacts, execute the prediction interface from the project root:

```bash
uv run --locked python predict.py \
  --institution 2 \
  --origin 2026-02-01T11:00:00Z \
  --capacity 250 \
  --quantile p90
```

The script initializes `ForecastEngine`, generates 24 hourly predictions, applies the selected planning margin, assesses capacity and prints a JSON response. It uses the same reusable prediction function as the web service.

The response includes forecast origin, model identity, planning quantile, hourly forecast records and a capacity summary. The web service exposes this functionality through `POST /forecast`; deployment instructions are provided in Section 7.

---

## 6. Reproducibility

### 6.1 Quick Start

The fastest way to evaluate CoreCapacity AI is to download the published runtime artifacts and start the application using Docker Compose.

Model retraining is not required for this deployment path.

#### Prerequisites

- Git
- Docker Engine or Docker Desktop
- Docker Compose
- Bash
- Python 3
- curl
- sha256sum
- Internet access for artifact and dependency downloads

The project was developed and validated using WSL Ubuntu 24.04 on Windows with Python 3.12.3.

#### 1. Clone the repository

```bash
git clone https://github.com/robanc/corecapacity-ai.git
cd corecapacity-ai
```

#### 2. Download the verified runtime artifacts

```bash
bash scripts/download_artifacts.sh
```

The installer downloads the versioned runtime archive, verifies its pinned SHA256 checksum, validates the archive contents, and installs the three required runtime artifacts.

The installer refuses to overwrite existing runtime files.

Runtime artifacts are available from:

[CoreCapacity AI v1.0.0 Release](https://github.com/robanc/corecapacity-ai/releases/tag/v1.0.0)

The compressed runtime archive is approximately 17.12 MiB.

See [ARTIFACTS.md](ARTIFACTS.md) for artifact details, integrity checks, licensing, and security considerations.

#### 3. Build the application images

Ensure Docker Engine or Docker Desktop is running.

```bash
docker compose build
```

#### 4. Start the application

```bash
docker compose up -d --no-build --wait --wait-timeout 180
```

#### 5. Verify application health

```bash
docker compose ps
curl -fsS http://127.0.0.1:8000/health
curl -fsS http://127.0.0.1:8501/_stcore/health
```

#### 6. Open the application

| Component | Local URL |
|---|---|
| Streamlit Dashboard | http://localhost:8501 |
| FastAPI Service | http://localhost:8000 |
| Swagger API Documentation | http://localhost:8000/docs |
| API Health Endpoint | http://localhost:8000/health |

These URLs are available after starting the application on your local machine.

A permanently hosted public service is not provided. Deployment screenshots and verification reports are included in the repository as demonstration evidence.

#### 7. Generate a sample forecast

Use the following inputs in the Streamlit dashboard:

| Input | Value |
|---|---|
| Institution | 2 |
| Forecast origin date | 2026-02-01 |
| Forecast origin hour | 11:00 UTC |
| Provisioned capacity | 250 Mbps |
| Planning quantile | P90 |

Click the forecast generation button to view the 24-hour forecast and capacity planning results.

Expected results:

| Output | Expected result |
|---|---:|
| Peak point forecast | 94.09 Mbps |
| Peak planning demand | 204.01 Mbps |
| Peak planning utilization | 81.60% |
| Overall capacity status | Warning |
| Recommended capacity | 292 Mbps |
| Additional capacity | 42 Mbps |
| Normal hours | 19 |
| Warning hours | 5 |
| Critical hours | 0 |

The same forecast can be requested directly from the API:

```bash
curl -fsS \
  -X POST http://127.0.0.1:8000/forecast \
  -H "Content-Type: application/json" \
  --data-binary @examples/forecast_request.json
```

#### 8. Stop the application

```bash
docker compose down
```

This stops and removes the project's application containers and Compose network while preserving the locally built images and downloaded runtime artifacts.

No paid cloud infrastructure is required.

### 6.2 Execution paths

CoreCapacity AI supports two independent workflows: deploying the published pretrained artifacts, or reproducing the complete machine learning experiment from the original dataset. Use separate fresh clones for these workflows because both installers protect existing artifacts against accidental overwrites.

### 6.3 Prerequisites and dataset acquisition

The validated environment is WSL Ubuntu 24.04, Python 3.12.3 and uv 0.11.2. Full reproduction requires Git, Bash, uv, internet access, sufficient disk space for the dataset and Python dependencies, and a local CPU. No GPU or paid cloud service is required. The original development environment occupied approximately 7.1 GB, excluding shared package caches and Docker images; allow additional space for downloads and temporary files.

The raw CESNET-TimeSeries26 institution-level hourly HDF5 dataset is not committed to Git. The acquisition script uses the official CESNET Time Series Zoo library with automatic download-source fallback. The raw file is approximately 507 MiB and is verified against the SHA256 value in [config/config.yaml](config/config.yaml).

- Dataset: [CESNET-TimeSeries26](https://zenodo.org/records/21945629)
- HDF5 distribution: [Zenodo record 23283552](https://zenodo.org/records/23283552)
- Acquisition implementation: [src/ingest.py](src/ingest.py)
- Attribution and licensing: [DATA_LICENSE.md](DATA_LICENSE.md)

### 6.4 Automated full reproduction

Start from a fresh clone without existing runtime artifacts:

```bash
git clone https://github.com/robanc/corecapacity-ai.git corecapacity-reproduction
cd corecapacity-reproduction
bash scripts/reproduce.sh
```

The [reproduction script](scripts/reproduce.sh) performs the following stages in order:

| Stage | Operation |
|---:|---|
| 1 | Install locked Python dependencies |
| 2 | Validate dependencies |
| 3 | Acquire the raw dataset if absent |
| 4 | Verify dataset integrity |
| 5 | Prepare hourly traffic data |
| 6 | Generate the EDA notebook |
| 7 | Execute the EDA notebook |
| 8 | Generate baseline forecasts |
| 9 | Build leakage-safe features |
| 10 | Train initial models |
| 11 | Preserve the initial best model |
| 12 | Tune XGBoost hyperparameters |
| 13 | Calibrate planning margins |
| 14 | Evaluate the held-out test set |
| 15 | Analyze feature importance |
| 16 | Generate the model notebook |
| 17 | Execute the model notebook |
| 18 | Run regression tests |
| 19 | Verify generated artifacts |

The script records execution logs under `reports/logs/`, stops on errors, and refuses to overwrite existing model artifacts. It does not start Docker containers or provision cloud resources.

### 6.5 Notebook reproduction

The automated workflow generates and executes both notebooks after preparing their required inputs. The notebooks document the analysis and consume outputs from the corresponding Python scripts.

- [01_eda.ipynb](notebooks/01_eda.ipynb): data exploration and preparation findings.
- [02_model_training.ipynb](notebooks/02_model_training.ipynb): baseline comparison, model selection, tuning, calibration, evaluation and feature importance.

After a successful full reproduction, the notebooks can also be executed individually from the project root:

```bash
env MPLBACKEND=module://matplotlib_inline.backend_inline uv run --locked jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=600 --ExecutePreprocessor.kernel_name=python3 notebooks/01_eda.ipynb
```

```bash
env MPLBACKEND=module://matplotlib_inline.backend_inline uv run --locked jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=600 --ExecutePreprocessor.kernel_name=python3 notebooks/02_model_training.ipynb
```

These commands update the notebook outputs in place. The full pipeline is required first if the underlying data and experiment outputs are absent.

### 6.6 Pretrained runtime artifacts

For application deployment without retraining, use a separate fresh clone and execute:

```bash
bash scripts/download_artifacts.sh
```

The installer retrieves the published [v1.0.0 runtime release](https://github.com/robanc/corecapacity-ai/releases/tag/v1.0.0), validates the pinned archive checksum and archive members, checks the bundled file hashes, and installs the following runtime files:

| Artifact | Purpose |
|---|---|
| `models/tuned_best_model.joblib` | Frozen trained forecasting pipeline |
| `models/calibration.json` | Institution-specific planning margins |
| `data/processed/hourly_traffic.parquet` | Historical traffic for inference and retrospective comparison |

The archive is approximately 17.12 MiB. The release tag predates later Kubernetes documentation; clone the current main branch to obtain the complete project instructions. Do not load untrusted Joblib artifacts.

### 6.7 Runtime integrity verification

From the project root, verify the three installed files:

```bash
sha256sum models/tuned_best_model.joblib models/calibration.json data/processed/hourly_traffic.parquet
```

Expected SHA256 values:

| Artifact | SHA256 |
|---|---|
| Tuned model | `0226c1b050f3a1553eed260c0127c11e36435314446bc177c5d3031f1016b5ff` |
| Calibration | `e8f23afebf2100447090123f8fcdb0d7d831fd48a4d16c901eed9a55a088bd6a` |
| Historical traffic | `cde0fa35b0feb9fb7432910b1ab6b38ff683da1643a234d796b410109e998f36` |

See [ARTIFACTS.md](ARTIFACTS.md) for archive integrity, distribution and security details.

### 6.8 Independent reproduction results

An isolated clone was used to reproduce the experiment on December 28, 2026. Pending dependency and reproduction-script changes were applied before the run. The original model remained unchanged.

| Verification | Result |
|---|---:|
| Pipeline stages | 19/19 |
| Compared artifacts, byte-identical | 7/7 |
| Numerical CSV comparisons | 16/16 |
| Generated PNG figures, byte-identical | 22/22 |
| Notebook code cells executed | 31/31 |
| Embedded notebook images after correction | 22/22 |
| Regression tests | 72/72 |
| Notebook execution errors | 0 |

The initial December 28 run reported approximately 333 seconds, but a timing anomaly makes this duration approximate. Notebook image embedding and elapsed-time measurement were subsequently corrected.

On December 30, 2026, the corrected reproduction pipeline was executed end-to-end in a fresh clone of the published repository at commit `fbb3747`.

| Final reproduction verification | Result |
|---|---|
| Total elapsed time | 340 seconds (5 minutes 40 seconds) |
| Pipeline stages | 19/19 completed |
| Regression tests | 72/72 passed |
| Required output artifacts | 11/11 verified |
| Byte-identical model and data artifacts | 7/7 |
| Notebook code cells | 31/31 executed |
| Embedded notebook figures | 22/22 |
| Notebook execution errors | 0 |
| Negative stage elapsed times | 0 |
| Exit code | 0 |

The corrected workflow reproduced the original model selection, hyperparameters, evaluation metrics, and runtime artifact checksums. Both previously identified reproduction issues were resolved.

Reproduction was performed locally on the same physical host in an isolated environment without paid cloud resources.


The reproduced validation WAPE was 25.284%, held-out test WAPE was 31.116%, and relative test improvement over daily naive was 20.068%. Byte-identical artifacts were observed on the tested machine and software environment, not guaranteed across platforms.

See [reproducibility verification report](reports/reproducibility.md) for the full evidence and corrections.

---

## 7. Model Deployment

### 7.1 Application architecture

The application separates model inference and capacity calculations from the user interface. FastAPI loads the frozen runtime artifacts, while Streamlit communicates with the service through HTTP requests.

```mermaid
flowchart LR
    U[User browser] --> D[Streamlit dashboard]
    U --> S[Swagger UI]
    D --> A[FastAPI service]
    S --> A
    A --> F[Forecast engine]
    M[Trained model] --> F
    H[Historical traffic] --> F
    C[Calibration margins] --> F
    F --> P[Capacity planner]
    P --> A
```

### 7.2 Run the native API

After completing Section 8 environment setup and obtaining the runtime artifacts, start the service from the project root:

```bash
uv run --locked python -m uvicorn api.main:app --host 127.0.0.1 --port 8000 --http h11
```

Keep this terminal running. In another terminal, verify health:

```bash
curl -fsS http://127.0.0.1:8000/health
```

Expected response:

```json
{"status":"healthy","model_loaded":true,"model":"xgboost_log_tuned","institutions":10,"forecast_horizon_hours":24}
```

Swagger documentation is available at http://localhost:8000/docs while the service is running.

### 7.3 REST API endpoints

| Method | Endpoint | Purpose |
|---|---|---|
| GET | `/` | Service overview |
| GET | `/health` | Health and model readiness |
| GET | `/institutions` | Supported institutions and available history |
| GET | `/model` | Model metadata |
| POST | `/forecast` | Generate forecasts and capacity recommendations |
| POST | `/historical-comparison` | Compare forecasts with available actual traffic |

Implementation: [api/main.py](api/main.py), [api/schemas.py](api/schemas.py), [predict.py](predict.py), and [src/inference.py](src/inference.py).

### 7.4 Forecast request and response

The request accepts an institution ID, a timezone-aware forecast origin aligned to an hour, a finite positive capacity in Mbps, and a planning quantile (`p80`, `p90`, or `p95`). The default planning quantile is P90.

Example request from [examples/forecast_request.json](examples/forecast_request.json):

```json
{
  "id_institution": 2,
  "forecast_origin": "2026-02-01T11:00:00Z",
  "capacity_mbps": 250,
  "planning_quantile": "p90"
}
```

```bash
curl -fsS -X POST http://127.0.0.1:8000/forecast \
  -H "Content-Type: application/json" \
  --data-binary @examples/forecast_request.json
```

The response contains 24 hourly forecast records and a capacity summary. Hourly fields include point forecast, planning margin, planning forecast, history coverage, utilization, headroom, risk classification and recommended capacity. Invalid requests are rejected through schema or application validation.

### 7.5 Capacity planning logic

The [capacity planner](src/capacity_planner.py) converts forecasts into decision-support metrics using user-provided capacity and configurable thresholds.

```mermaid
flowchart TD
    A[Institution, origin, capacity, quantile] --> B[Validate request and retrieve history]
    B --> C[Generate inference features]
    C --> D[24-hour point forecast]
    D --> E[Apply institution planning margin]
    E --> F[Calculate planning utilization]
    F --> G{Capacity risk}
    G -->|Below 70%| H[Normal]
    G -->|70% to below 85%| I[Warning]
    G -->|85% or above| J[Critical]
    H --> K[Capacity recommendation]
    I --> K
    J --> K
```

| Calculation | Formula |
|---|---|
| Planning utilization (%) | 100 × planning demand / provisioned capacity |
| Available headroom (Mbps) | Provisioned capacity − planning demand |
| Recommended capacity (Mbps) | Ceiling of peak planning demand / warning threshold |
| Additional capacity (Mbps) | Maximum of zero and recommended minus current capacity |

The default warning threshold is 70% and the critical threshold is 85%. Over-capacity hours count planning utilization strictly greater than 100%. The recommendation is an engineering planning estimate, not an automatic provisioning action.

### 7.6 Run the native dashboard

With the API running, open another terminal in the project root:

```bash
CORECAPACITY_API_URL=http://127.0.0.1:8000 uv run --locked streamlit run dashboard/app.py --server.address=127.0.0.1 --server.port=8501 --server.headless=true
```

Open http://localhost:8501 in a browser. The dashboard provides five views: Traffic forecast, Capacity risk, Data quality, Model performance and Historical comparison.

![Capacity risk dashboard](reports/evidence/kubernetes/screenshots/04-historical-capacity-risk.png)

Stop the native API and dashboard with Ctrl+C in their respective terminals before starting Docker Compose or Kubernetes on the same ports.

### 7.7 Historical comparison and future forecasts

The historical comparison endpoint uses the same forecast inputs:

```bash
curl -fsS -X POST http://127.0.0.1:8000/historical-comparison \
  -H "Content-Type: application/json" \
  --data-binary @examples/forecast_request.json
```

The historical example has 24 available actual observations. Its retrospective MAE is 17.99 Mbps, RMSE is 19.19 Mbps, WAPE is 41.95%, and empirical planning coverage is 100% for that individual day. These values are scenario-specific and do not replace the aggregate held-out test results.

![Historical comparison](reports/evidence/kubernetes/screenshots/08-actual-vs-forecast.png)

For a forecast origin of `2026-06-30T21:00:00Z`, the subsequent 24 hours extend beyond the available dataset. Forecasts and planning recommendations are still generated, but actual observations and retrospective error metrics are unavailable. Missing actuals are represented as null rather than zero. CSV and JSON comparison exports are supported.

![Future forecast without actuals](reports/evidence/kubernetes/screenshots/12-future-unavailable-actuals.png)

### 7.8 Deployment evidence

The service has been functionally validated in native Python, Docker Compose and local Kubernetes environments. The same sample forecast and historical comparison responses were byte-identical across the tested deployments on the same host.

See [Docker deployment verification](reports/deployment_verification.md), [Kubernetes verification](reports/kubernetes_verification.md), and [deployment screenshots](reports/evidence/kubernetes/screenshots/). No permanently hosted public service is provided. An intermittent Streamlit ASGI response error was observed during deployment testing; the root cause remains unresolved, although health checks and tested application functions continued to pass.

---

## 8. Dependency and Environment Management

### 8.1 Python and dependency files

The project uses Python 3.12 and uv for environment management. The tested interpreter is Python 3.12.3 and the tested uv version is 0.11.2.

| File | Purpose |
|---|---|
| [.python-version](.python-version) | Python version selection |
| [pyproject.toml](pyproject.toml) | Project dependencies and pytest configuration |
| [uv.lock](uv.lock) | Resolved Python dependency lock |
| [requirements/api.txt](requirements/api.txt) | Direct API runtime dependencies |
| [requirements/api.lock.txt](requirements/api.lock.txt) | Pinned API runtime dependencies |
| [requirements/dashboard.txt](requirements/dashboard.txt) | Direct dashboard runtime dependencies |
| [requirements/dashboard.lock.txt](requirements/dashboard.lock.txt) | Pinned dashboard runtime dependencies |

The primary development environment includes data acquisition, pandas, NumPy, scikit-learn, XGBoost, PyTables, PyArrow, Jupyter, FastAPI, Streamlit and pytest. PyTables 3.11.1 is explicitly declared for HDF5 processing. Container environments use separate runtime dependency sets to avoid installing the full training environment.

### 8.2 Create and install the virtual environment

Install uv using the official [installation instructions](https://docs.astral.sh/uv/getting-started/installation/) if it is not already available.

From the project root on Linux or WSL:

```bash
uv --version
uv sync --locked --python 3.12
```

The sync command creates the project-local `.venv` when needed and installs dependencies from the lock file, including the default development dependency group.

Activate the virtual environment:

```bash
source .venv/bin/activate
python --version
```

For Windows PowerShell, the activation command is `.venv\Scripts\Activate.ps1` when the environment was created natively on Windows. The documented full workflow was validated on WSL, not native Windows.

Alternatively, use `uv run --locked` to execute commands in the project environment without manual activation.

### 8.3 Verify the environment

```bash
uv lock --check
uv pip check
```

After obtaining the runtime artifacts or reproducing the experiment, run the regression suite:

```bash
uv run --locked pytest -q
```

The validated suite contains 72 tests. Deactivate the manually activated environment when finished:

```bash
deactivate
```

### 8.4 Runtime dependency isolation

The API and dashboard Dockerfiles install their respective pinned runtime requirement files. This separates deployment dependencies from training, tuning and notebook dependencies. Docker build and execution instructions are provided in Section 9.

The lock files support repeatable dependency resolution. They do not guarantee identical numerical results on all hardware, operating systems or future container base images.

---

## 9. Containerization

### 9.1 Container architecture

CoreCapacity AI separates the forecasting API and interactive dashboard into two independently built containers. Docker Compose connects them through a dedicated application network.

```mermaid
flowchart LR
    B[Local browser] -->|localhost:8501| D[Streamlit dashboard]
    B -->|localhost:8000| A[FastAPI service]
    D -->|api:8000| A
    M[Model and calibration] -->|Read-only mount| A
    H[Historical traffic parquet] -->|Read-only mount| A
```

The dashboard communicates with the API rather than loading the model directly. Runtime artifacts remain outside the container images, allowing the same verified files to be used by native Python, Docker and Kubernetes deployments.

### 9.2 Dockerfiles and runtime dependencies

| Component | API | Dashboard |
|---|---|---|
| Dockerfile | [Dockerfile.api](Dockerfile.api) | [Dockerfile.dashboard](Dockerfile.dashboard) |
| Image | `corecapacity-api:1.0.0` | `corecapacity-dashboard:1.0.0` |
| Base image | `python:3.12-slim` | `python:3.12-slim` |
| Runtime dependencies | [api.lock.txt](requirements/api.lock.txt) | [dashboard.lock.txt](requirements/dashboard.lock.txt) |
| Application port | 8000 | 8501 |
| Health endpoint | `/health` | `/_stcore/health` |

The API image includes the forecasting engine, capacity planner, configuration and prediction interface. It installs `libgomp1` for the numerical runtime and starts Uvicorn using the h11 HTTP implementation.

The dashboard image includes the Streamlit application and model evaluation metadata. Its API destination is configured using `CORECAPACITY_API_URL`.

The [.dockerignore](.dockerignore) excludes local environments, raw and processed datasets, model artifacts and development-only files from the build context. The API receives the required runtime files through read-only mounts.

### 9.3 Docker Compose orchestration

The [compose.yaml](compose.yaml) defines both application services, their health checks, internal networking and runtime artifact mounts. The dashboard depends on a healthy API service before startup.

The host ports are bound to localhost. This is a local demonstration configuration, not a production public-facing deployment.

### 9.4 Build and run

Prerequisites: Docker Engine or Docker Desktop with Docker Compose, the cloned repository and the three runtime artifacts described in Section 6. Run the following commands from the repository root.

For a fresh clone without existing runtime artifacts:

```bash
bash scripts/download_artifacts.sh
```

If the artifacts already exist and have been verified, skip the download step. The installer deliberately refuses to overwrite existing files.

Build the application images:

```bash
docker compose build
```

Start both services and wait for health checks:

```bash
docker compose up -d --no-build --wait --wait-timeout 180
```

Inspect the service status and health endpoints:

```bash
docker compose ps
curl -fsS http://127.0.0.1:8000/health
curl -fsS http://127.0.0.1:8501/_stcore/health
```

Open the dashboard at <http://localhost:8501> or the interactive API documentation at <http://localhost:8000/docs>.

Send a sample forecast request:

```bash
curl -fsS -X POST http://127.0.0.1:8000/forecast \
  -H 'Content-Type: application/json' \
  --data-binary @examples/forecast_request.json
```

### 9.5 Deployment validation

The application was validated in the original development repository and in a separate fresh clone of the public `v1.0.0` release on the same host.

| Verification | Result |
|---|---|
| Public release artifact installation | Passed |
| Runtime artifact SHA256 checks | 3 of 3 passed |
| API and dashboard container health | Passed |
| Native versus original Docker response comparisons | 8 of 8 passed |
| Institution endpoint checks | 10 of 10 passed |
| Invalid request checks | 6 of 6 passed |
| Original versus fresh-clone Docker response comparisons | 2 of 2 byte-identical |
| Historical and future dashboard workflows | Passed |
| CSV and JSON export consistency | Passed |

The fresh-clone build initially encountered a package download timeout; a subsequent build succeeded. This verifies functional deployment on the tested host, not byte-identical image builds or independent hardware portability.

An intermittent Streamlit ASGI response error was observed during deployment testing. The services remained healthy and no functional impact was observed in the tested workflows. Its root cause has not been established.

Detailed evidence: [Docker deployment verification report](reports/deployment_verification.md).

### 9.6 Cleanup

Stop the application when finished:

```bash
docker compose down
```

This removes the project containers and Compose network while preserving images and runtime artifacts. No paid cloud resources are required. Avoid global Docker pruning commands if other projects share the host.

---

## 10. Cloud Deployment - Local Kubernetes

### 10.1 Deployment approach

The project implements and validates a local Kubernetes deployment using kind (Kubernetes in Docker). This is the local Kubernetes option for the ML Zoomcamp cloud deployment criterion; it is not a managed cloud deployment or a permanently hosted public service.

The complete deployment procedure is provided in [k8s/README.md](k8s/README.md). The following steps summarize the tested architecture and workflow.

### 10.2 Kubernetes architecture

```mermaid
flowchart TB
    B[Local browser and API client]
    B -->|Port forward 8501| DS[Dashboard ClusterIP service]
    B -->|Port forward 8000| AS[API ClusterIP service]
    subgraph K[kind cluster - corecapacity-ai namespace]
        DS --> DP[Dashboard pod]
        DP -->|corecapacity-api:8000| AS
        AS --> AP[API pod]
        R[Read-only runtime artifact mounts] --> AP
    end
```

The validated configuration uses one control-plane node and one replica of each application. Both services are ClusterIP services. Local port forwarding provides access without a public load balancer or ingress controller.

### 10.3 Deployment manifests

| File | Purpose |
|---|---|
| [kind-config.template.yaml](k8s/kind-config.template.yaml) | Local cluster configuration and artifact mounts |
| [namespace.yaml](k8s/namespace.yaml) | Dedicated application namespace |
| [api-deployment.yaml](k8s/api-deployment.yaml) | API workload, resources, probes and volumes |
| [api-service.yaml](k8s/api-service.yaml) | Internal API service |
| [dashboard-deployment.yaml](k8s/dashboard-deployment.yaml) | Dashboard workload, resources and probes |
| [dashboard-service.yaml](k8s/dashboard-service.yaml) | Internal dashboard service |
| [kustomization.yaml](k8s/kustomization.yaml) | Consolidated deployment resources |

The workloads use locally loaded images with `imagePullPolicy: Never`. Startup, readiness and liveness probes check application health. Resource requests and limits constrain the workloads on the local node.

Runtime artifacts are mounted into the kind node and then into the API pod using read-only hostPath volumes. This is appropriate for the demonstrated single-node local deployment; a multi-node production deployment would require a different artifact distribution and storage strategy.

### 10.4 Prerequisites and cluster creation

The tested environment used Docker Desktop with WSL Ubuntu 24.04, kind v0.33.0, kubectl v1.36.1 and Kubernetes v1.37.0. Obtain the tools and verify the runtime artifacts as described in the [Kubernetes deployment guide](k8s/README.md).

Stop the project's Compose deployment first if it is using ports 8000 and 8501. Build the two application images if they are not already available:

```bash
docker compose build
```

Generate the kind configuration from the template using the current repository path:

```bash
KIND_CONFIG=$(mktemp --suffix=.yaml)
python3 - "$KIND_CONFIG" <<'PY'
from pathlib import Path
import sys
root = Path.cwd().resolve()
template = (root / 'k8s/kind-config.template.yaml').read_text()
Path(sys.argv[1]).write_text(template.replace('__PROJECT_ROOT__', str(root)))
PY
```

Create the dedicated cluster using the tested node image:

```bash
kind create cluster --name corecapacity \
  --image kindest/node@sha256:a1ed56cfb0e7b93589bdf97c8cd566405a265939e3620fc4f5de89adff580ae5 \
  --config "$KIND_CONFIG" --wait 300s
rm -f "$KIND_CONFIG"
```

Do not create a second cluster with the same name if it already exists. The full guide provides additional prerequisite and artifact checks.

### 10.5 Load images and deploy

```bash
kind load docker-image corecapacity-api:1.0.0 corecapacity-dashboard:1.0.0 \
  --name corecapacity
kubectl --context kind-corecapacity apply -k k8s/
```

Wait for the workloads and inspect the deployment:

```bash
kubectl --context kind-corecapacity -n corecapacity-ai rollout status deployment/corecapacity-api --timeout=300s
kubectl --context kind-corecapacity -n corecapacity-ai rollout status deployment/corecapacity-dashboard --timeout=300s
kubectl --context kind-corecapacity get nodes
kubectl --context kind-corecapacity -n corecapacity-ai get pods,deployments,services
```

### 10.6 Access the application

Run the following commands in two separate terminals and leave them running during the demonstration.

API port forwarding:

```bash
kubectl --context kind-corecapacity -n corecapacity-ai port-forward svc/corecapacity-api 8000:8000
```

Dashboard port forwarding:

```bash
kubectl --context kind-corecapacity -n corecapacity-ai port-forward svc/corecapacity-dashboard 8501:8501
```

Open <http://localhost:8501> for the dashboard or <http://localhost:8000/docs> for Swagger. Verify the health endpoints and submit the sample forecast request using the commands in Section 9.4.

### 10.7 Deployment verification

Both workloads reached the ready state with zero restarts during the recorded validation. The API loaded the selected model and reported ten supported institutions and a 24-hour forecast horizon.

The original Docker, fresh-clone Docker and local Kubernetes deployments produced byte-identical responses for the tested forecast and historical-comparison requests. All eight recorded Kubernetes equivalence checks passed, including the expected 24 hourly records for each endpoint.

Two intermittent Streamlit ASGI errors were observed during Kubernetes testing, consistent with the previously observed Docker issue. No functional impact was observed in the tested workflows, and both workloads remained healthy. The underlying cause remains unresolved.

See the [Kubernetes verification report](reports/kubernetes_verification.md) and the [deployment evidence directory](reports/evidence/kubernetes/) for the recorded results.

### 10.8 Demonstration screenshots

The following screenshots document the working local Kubernetes deployment. They provide demonstration evidence without requiring a permanently running public endpoint.

![Kubernetes deployment status](reports/evidence/kubernetes/screenshots/01-kubernetes-deployment.png)

*Local Kubernetes workloads and services.*

![Swagger API documentation](reports/evidence/kubernetes/screenshots/02-api-swagger.png)

*Interactive FastAPI documentation.*

![Historical evaluation](reports/evidence/kubernetes/screenshots/07-historical-evaluation.png)

*Retrospective evaluation using available observed traffic.*

![Actual versus forecast](reports/evidence/kubernetes/screenshots/08-actual-vs-forecast.png)

*Historical point and planning forecasts compared with observed traffic.*

![Future capacity risk](reports/evidence/kubernetes/screenshots/11-future-capacity-risk.png)

*Capacity assessment for a forecast beyond the available historical observations.*

![Future unavailable actuals](reports/evidence/kubernetes/screenshots/12-future-unavailable-actuals.png)

*Future forecasts correctly report unavailable actuals rather than fabricated accuracy metrics.*

The full collection of twelve screenshots is available in [Kubernetes screenshots](reports/evidence/kubernetes/screenshots/).

### 10.9 Cleanup and cost control

Stop both port-forward processes with Ctrl+C. Delete only the dedicated project cluster when it is no longer needed:

```bash
kind delete cluster --name corecapacity
kind get clusters
```

The recorded validation concluded with the dedicated cluster deleted, no project application containers running, and the verified runtime artifacts and application images preserved.

This local deployment requires no paid cloud infrastructure. The consolidated Kubernetes guide has not been independently rerun in its entirety; the recorded deployment and individual verification steps were completed successfully.

---

## 11. Testing and Validation

### 11.1 Automated regression tests

The project includes 72 automated regression tests covering forecasting, capacity planning, historical comparison and API behavior.

| Test module | Tests | Coverage |
|---|---:|---|
| [test_inference.py](tests/test_inference.py) | 22 | Feature parity, forecast consistency, origin validation and leakage safeguards |
| [test_capacity_planner.py](tests/test_capacity_planner.py) | 18 | Utilization, risk thresholds, headroom and capacity recommendations |
| [test_historical_comparison.py](tests/test_historical_comparison.py) | 10 | Observed and missing actuals, retrospective metrics and planning coverage |
| [test_api.py](tests/test_api.py) | 22 | API responses, input validation and forecasting endpoints |
| **Total** | **72** | **All passed in recorded validation** |

After installing the locked environment and obtaining the runtime artifacts, execute from the project root:

```bash
uv run --locked pytest -q
```

The regression suite requires the runtime artifacts described in Section 6. Passing tests establish the tested behavior, not a guarantee of production reliability.

### 11.2 Deployment validation

| Validation activity | Recorded result |
|---|---|
| Native versus Docker response parity | 8 of 8 checks passed |
| Docker forecasts across supported institutions | 10 of 10 successful |
| Docker invalid-input checks | 6 of 6 passed |
| Fresh-clone Docker deployment | Both services healthy |
| Fresh-clone response comparison | Both sample API responses matched the original deployment byte for byte |
| Kubernetes deployment | Both application pods ready, zero restarts at final verification |
| Kubernetes response equivalence | 8 of 8 checks passed |
| Historical and future dashboard scenarios | Manually validated |
| CSV and JSON historical comparison exports | Equivalent after timestamp and missing-value normalization |

The original Docker validation included 96 automated checks (72 regression tests and 24 deployment checks). Subsequent deployment checks are separate verification activities, not additional unique unit tests.

### 11.3 Reproduction and artifact integrity

The independent reproduction was performed in a separate clone on the same host. Seven generated model and data artifacts matched byte for byte, sixteen metric CSV comparisons passed within numerical tolerance after excluding timing fields, and all 22 analysis figures matched. The notebook display issue discovered during reproduction was corrected and both notebooks were subsequently executed with all expected embedded figures.

The corrected complete reproduction pipeline passed a fresh end-to-end rerun on December 30, 2026, completing all 19 stages in 340 seconds. All 72 regression tests passed, all 31 notebook code cells executed without errors, all 22 expected notebook figures were embedded, and seven generated model and data artifacts matched the original project byte for byte.

The published runtime archive and its three installed runtime artifacts were also independently checksum-verified in a fresh reviewer clone.


### 11.4 Supporting verification evidence

| Evidence | Description |
|---|---|
| [Reproducibility report](reports/reproducibility.md) | Independent reproduction, artifact comparisons and notebook correction |
| [Docker deployment verification](reports/deployment_verification.md) | Fresh-clone installation, build, health checks and response parity |
| [Kubernetes verification](reports/kubernetes_verification.md) | Local cluster deployment, API equivalence and dashboard checks |
| [Kubernetes evidence](reports/evidence/kubernetes/) | Recorded deployment status, health responses and screenshots |
| [Evaluation metrics](reports/metrics/) | Baseline, model, calibration, tuning and held-out test results |
| [Analysis figures](reports/figures/) | EDA, model evaluation and feature importance visualizations |

These reports document the observed results and known issues. They do not imply that every possible deployment environment has been tested.

---

## 12. Project Structure

The following tree summarizes the principal repository files and directories. Generated datasets and model binaries are intentionally excluded from Git and are obtained through reproduction or the runtime release.

```text
corecapacity-ai/
├── README.md
├── LICENSE
├── DATA_LICENSE.md
├── ARTIFACTS.md
├── pyproject.toml
├── uv.lock
├── .python-version
├── train.py
├── predict.py
├── Dockerfile.api
├── Dockerfile.dashboard
├── compose.yaml
├── .dockerignore
├── .streamlit/
│   └── config.toml
├── config/
│   └── config.yaml
├── data/
│   ├── raw/
│   └── processed/
├── models/
├── notebooks/
│   ├── 01_eda.ipynb
│   └── 02_model_training.ipynb
├── src/
│   ├── ingest.py
│   ├── prepare.py
│   ├── baseline.py
│   ├── features.py
│   ├── tune.py
│   ├── calibrate.py
│   ├── evaluate.py
│   ├── feature_importance.py
│   ├── inference.py
│   ├── capacity_planner.py
│   ├── historical_comparison.py
│   ├── create_eda_notebook.py
│   └── create_model_notebook.py
├── api/
│   ├── main.py
│   └── schemas.py
├── dashboard/
│   ├── app.py
│   ├── api_client.py
│   └── historical_view.py
├── examples/
│   └── forecast_request.json
├── requirements/
│   ├── api.txt
│   ├── api.lock.txt
│   ├── dashboard.txt
│   └── dashboard.lock.txt
├── scripts/
│   ├── reproduce.sh
│   └── download_artifacts.sh
├── k8s/
│   ├── README.md
│   ├── kind-config.template.yaml
│   ├── namespace.yaml
│   ├── api-deployment.yaml
│   ├── api-service.yaml
│   ├── dashboard-deployment.yaml
│   ├── dashboard-service.yaml
│   └── kustomization.yaml
├── tests/
│   ├── test_api.py
│   ├── test_capacity_planner.py
│   ├── test_historical_comparison.py
│   └── test_inference.py
└── reports/
    ├── eda_findings.md
    ├── reproducibility.md
    ├── deployment_verification.md
    ├── kubernetes_verification.md
    ├── figures/
    ├── metrics/
    └── evidence/kubernetes/
```

The tree is selective rather than an exhaustive inventory. The API entry point is `api/main.py`; the standalone prediction entry point is `predict.py`.

---

## 13. Limitations and Future Improvements

### 13.1 Dataset and operational assumptions

- CESNET measurements represent research-network institution traffic, not commercial 5G packet-core telemetry. The project demonstrates transferable forecasting and planning methods rather than a validated mobile-core capacity model.
- The model supports ten selected institutions; generalization to unseen institutions has not been established.
- Hourly average throughput cannot capture instantaneous peaks or short-duration congestion.
- Provisioned capacity is supplied by the user, not inferred from verified infrastructure inventory. Recommendations are conditional on this assumption and the configured utilization thresholds.
- Missing observations are not evidence of zero traffic or confirmed network outages. Test-period data coverage is lower than training coverage.
- Forecasts use historical observations and calendar features, not live telemetry. Predictions beyond the available observations cannot be retrospectively scored until actual measurements are available.

### 13.2 Forecast accuracy and uncertainty

The tuned model improves held-out WAPE by approximately 20.07% relative to the daily naive baseline on common evaluation observations. Nevertheless, its test WAPE is 31.116%, and substantial errors remain during high-demand periods.

The initial XGBoost model achieves slightly lower test WAPE than the tuned model. The tuned model is retained because it was selected using validation results before held-out testing, avoiding test-driven model selection.

Planning margins are empirical residual quantiles estimated on validation data, which was also used for model selection. P90 coverage decreases from 89.989% on validation to 86.493% on the common held-out test observations. These estimates are not guaranteed prediction intervals, and high-demand underprediction remains a concern even after calibration.

Capacity recommendations are decision-support estimates, not automated provisioning instructions or service-level guarantees.

### 13.3 Deployment and reproducibility limitations

- An intermittent Streamlit ASGI response-order exception was observed during Docker and Kubernetes validation. No functional impact was observed in the completed checks, but the root cause remains unconfirmed.
- The deployment is local, with no permanently hosted public service, production authentication, TLS termination or high-availability configuration.
- Kubernetes validation used a single-node kind cluster and read-only local artifact mounts. It does not establish multi-node portability or production scalability.
- Independent reproduction and fresh-clone deployment were conducted on the same host, not a separate physical machine.
- The corrected full reproduction script passed end-to-end validation in a fresh clone on the same physical host. Reproduction on a different physical machine or operating system has not been established.
- The consolidated Kubernetes guide has not been independently rerun as a single procedure from beginning to end, although the individual deployment steps and resulting application behavior were validated.
- Locked Python dependencies do not guarantee byte-identical results across platforms or future base-image changes.

### 13.4 Future improvements

| Area | Potential improvement |
|---|---|
| Forecasting | Evaluate direct quantile models, peak-weighted objectives and additional seasonal methods |
| Calibration | Reserve a separate calibration period and evaluate rolling or adaptive calibration |
| Generalization | Validate on more institutions and independent network datasets |
| Data engineering | Integrate live telemetry, inventory and finer-grained traffic measurements |
| Monitoring | Add drift detection, forecast error tracking and data freshness alerts |
| Capacity planning | Incorporate redundancy, growth scenarios, link constraints and investment costs |
| Deployment | Resolve the ASGI exception, add authentication and test multi-node orchestration |
| Reproducibility | Validate on another host and pin container base-image digests |

These are future opportunities, not implemented features or claims of current production readiness.

---

## 14. References and Acknowledgments

### 14.1 Dataset attribution

Josef Koumar, Karel Hynek, Kamil Jeřábek and Pavel Šiška. *CESNET-TimeSeries26: A Multi-Year Network Traffic Time Series Dataset for Annual Seasonality, Concept Drift, and Long-Term Anomaly Detection.*

- [Dataset record and documentation](https://zenodo.org/records/21945629) — DOI: [10.5281/zenodo.21945629](https://doi.org/10.5281/zenodo.21945629)
- [HDF5 dataset files, part 4 of 4](https://zenodo.org/records/23283552) — DOI: [10.5281/zenodo.23283552](https://doi.org/10.5281/zenodo.23283552)
- [CESNET Time Series Zoo dataset documentation](https://cesnet.github.io/cesnet-tszoo/cesnet_timeseries26/)

The project uses a selected and transformed subset of the original dataset. See [DATA_LICENSE.md](DATA_LICENSE.md) for attribution, transformations, licensing and source integrity information.

### 14.2 Course and technical references

- [DataTalks.Club Machine Learning Zoomcamp](https://github.com/DataTalksClub/machine-learning-zoomcamp)
- [scikit-learn documentation](https://scikit-learn.org/stable/)
- [XGBoost documentation](https://xgboost.readthedocs.io/)
- [FastAPI documentation](https://fastapi.tiangolo.com/)
- [Streamlit documentation](https://docs.streamlit.io/)
- [uv documentation](https://docs.astral.sh/uv/)
- [Docker Compose documentation](https://docs.docker.com/compose/)
- [Kubernetes documentation](https://kubernetes.io/docs/)
- [kind documentation](https://kind.sigs.k8s.io/)

Acknowledgments to DataTalks.Club for the Machine Learning Zoomcamp curriculum, the CESNET dataset authors for making network traffic research data available, and the open-source communities whose tools support this implementation.

---

## 15. Author and License

**Author:** Rolando Bancod

**Project:** CoreCapacity AI — Intelligent Network Traffic Forecasting and Capacity Planning

**Course:** Machine Learning Zoomcamp 2026 — Capstone Project

**Repository:** [robanc/corecapacity-ai](https://github.com/robanc/corecapacity-ai)

**Runtime release:** [v1.0.0](https://github.com/robanc/corecapacity-ai/releases/tag/v1.0.0)

The project combines network engineering and capacity planning concepts with machine learning, reproducible experimentation and application deployment.

Original project code and documentation are licensed under the [MIT License](LICENSE). Original model and calibration contributions are covered to the extent of the author's rights, as described in [ARTIFACTS.md](ARTIFACTS.md). CESNET source data and derived data remain subject to Creative Commons Attribution 4.0 terms; see [DATA_LICENSE.md](DATA_LICENSE.md). Third-party dependencies retain their respective licenses.

Copyright (c) 2026 Rolando Bancod.

This project is an educational and engineering demonstration. It is not a production network management system and does not guarantee forecast accuracy, infrastructure availability or service reliability.
