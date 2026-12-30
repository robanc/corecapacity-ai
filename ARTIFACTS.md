# CoreCapacity AI - Runtime Artifacts

## 1. Overview

CoreCapacity AI separates application source code from generated machine learning artifacts and processed historical data.

This approach keeps the Git repository lightweight and supports reproducible deployment.

## 2. Required Runtime Artifacts

| Artifact | Purpose |
|---|---|
| models/tuned_best_model.joblib | Trained XGBoost forecasting pipeline |
| models/calibration.json | Institution-specific planning margins |
| data/processed/hourly_traffic.parquet | Prepared historical traffic observations |

All three artifacts are required by the forecasting API.

## 3. Model Information

- Model: Tuned XGBoost regressor
- Model identifier: xgboost_log_tuned
- Target transformation: Logarithmic
- Forecast horizon: 24 hours
- Supported institutions: 10
- Number of original model features: 36
- Number of transformed model features: 45
- Number of estimators: 600
- Maximum tree depth: 8
- Learning rate: 0.03
- Minimum child weight: 5

The model was selected using chronological validation data and evaluated on a held-out test partition.

## 4. Model Performance

| Metric | Result |
|---|---:|
| Validation WAPE | 25.284% |
| Test WAPE | 31.116% |
| Test daily naive WAPE | 38.928% |
| Relative test improvement | 20.068% |
| Test P90 planning coverage | 86.493% |

Planning coverage is empirical and does not guarantee future coverage.

## 5. Artifact Integrity

SHA256 checksums:

| Artifact | SHA256 |
|---|---|
| models/tuned_best_model.joblib | 0226c1b050f3a1553eed260c0127c11e36435314446bc177c5d3031f1016b5ff |
| models/calibration.json | e8f23afebf2100447090123f8fcdb0d7d831fd48a4d16c901eed9a55a088bd6a |
| data/processed/hourly_traffic.parquet | cde0fa35b0feb9fb7432910b1ab6b38ff683da1643a234d796b410109e998f36 |

These artifacts were independently reproduced with byte-identical checksums in the tested local environment.

See reports/reproducibility.md for validation details.

## 6. Licensing

Original CoreCapacity AI software and documentation are licensed under MIT.

Original model and calibration contributions are offered under MIT to the extent that the project author holds the applicable rights.

The historical traffic artifact contains adapted CESNET data and is subject to the applicable dataset license.

See LICENSE and DATA_LICENSE.md for details.

Third-party software and dependencies retain their respective licenses.

## 7. Distribution

The runtime artifacts are excluded from Git tracking.

The verified runtime artifacts are available through the [CoreCapacity AI v1.0.0 GitHub Release](https://github.com/robanc/corecapacity-ai/releases/tag/v1.0.0), supporting quick-start deployment without model retraining.

The release archive has been integrity-verified and successfully used for fresh-clone Docker deployment and local Kubernetes deployment.

Both the original CESNET dataset and its HDF5 distribution have been verified as CC BY 4.0. The adapted historical traffic artifact retains CC BY 4.0 licensing.

## 8. Full Reproduction

The runtime artifacts can also be regenerated from the original dataset using:

`bash scripts/reproduce.sh`

Run the reproduction script in a fresh repository clone.

## 9. Security

The trained model is serialized using Joblib.

Joblib artifacts must only be loaded from trusted sources because deserialization can execute arbitrary code.

Verify the published SHA256 checksums before loading downloaded artifacts.

The Docker Compose deployment mounts the runtime artifacts into the API container as read-only files.
