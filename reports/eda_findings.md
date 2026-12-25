# CoreCapacity AI - EDA Findings

## Dataset

- Source: CESNET-TimeSeries26
- Selected institutions: 10
- Hourly observations: 239,020
- Observed records: 234,501
- Missing observations: 4,519
- Duplicate institution-hour records: 0
- Period: October 2023 to June 2026

## Data quality

Training coverage is 99.99%, validation coverage
is 99.53%, and test coverage is 87.93%.

Documented infrastructure-wide collection gaps
likely explain much of the missing test data.

Missing traffic observations are not treated as
zero traffic.

## Target distribution

Training throughput is strongly right-skewed.

- Mean: 90.70 Mbps
- Median: 60.08 Mbps
- P95: 258.64 Mbps
- P99: 449.31 Mbps
- Maximum: 25.91 Gbps

Log transformation produces a more balanced
distribution and will be evaluated during training.

## Seasonality

Daily and weekly traffic patterns are evident.

Most institutions experience reduced weekend
traffic, although patterns vary by institution.

Institution 2 exhibits relatively sustained demand
throughout the week.

## Autocorrelation

Several institutions exhibit strong correlations
at 24-hour and 168-hour lags.

Institution 49 has substantially weaker raw
seasonal autocorrelation and an extreme traffic
observation that requires investigation.

## Feature correlations

Packet count and throughput have a correlation
of approximately 0.98.

Flow count and throughput have a correlation
of approximately 0.55.

Contemporaneous packet and flow counts will not
be used as future forecasting inputs.

## Modeling decisions

- Chronological train, validation and test splits.
- Daily and weekly seasonal naive baselines.
- Institution-specific and calendar features.
- Historical lag and rolling-window features.
- Compare original and log-transformed targets.
- Evaluate Ridge, Random Forest and XGBoost.
- Prevent future information leakage.
- Evaluate performance using MAE, RMSE and WAPE.
- Preserve the test set for final model evaluation.

## Business limitations

The dataset represents research and education
network traffic rather than a commercial 5G core.

Throughput represents hourly average traffic,
not instantaneous peak bandwidth.

Provisioned capacity and utilization thresholds
are configurable assumptions for demonstration.
