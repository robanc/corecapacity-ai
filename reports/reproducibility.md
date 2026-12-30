# CoreCapacity AI - Reproducibility Validation

## 1. Validation Summary

- Validation date: December 28, 2026
- Source repository: robanc/corecapacity-ai
- Base commit: 96cc556
- Platform: WSL Ubuntu 24.04
- Python: 3.12.3
- uv: 0.11.2
- Execution: Local CPU
- Paid cloud resources: None

The experiment was reproduced in an isolated GitHub clone with no existing raw dataset, processed data, trained models, or virtual environment.

Pending reproduction script and dependency changes were applied to the isolated clone before execution.

## 2. Reproduction Command

From a fresh clone, execute:

`bash scripts/reproduce.sh`

The automated workflow installs locked dependencies, acquires and verifies the dataset, prepares the data, trains and tunes models, calibrates planning margins, evaluates the held-out test set, generates feature importance reports, executes both notebooks, and runs automated regression tests.

## 3. Execution Results

| Validation | Result |
|---|---|
| Pipeline stages | 19/19 completed |
| Pipeline exit code | 0 |
| Reported initial runtime | 333 seconds |
| Dataset integrity | SHA256 verified |
| Runtime and experiment artifacts | 7/7 byte-identical |
| Experiment metrics CSV files | 16/16 numerical matches |
| Generated PNG figures | 22/22 byte-identical |
| Notebook code cells | 31/31 executed |
| Notebook embedded images | 22/22 verified after correction |
| Notebook execution errors | 0 |
| Automated regression tests | 72/72 passed |

## 4. Reproduced Model Performance

| Metric | Original | Reproduced |
|---|---:|---:|
| Validation daily naive WAPE | 33.577% | 33.577% |
| Validation tuned XGBoost WAPE | 25.284% | 25.284% |
| Test daily naive WAPE | 38.928% | 38.928% |
| Test tuned XGBoost WAPE | 31.116% | 31.116% |
| Relative test improvement | 20.068% | 20.068% |
| P90 test planning coverage | 86.493% | 86.493% |

## 5. Artifact Integrity

The following artifacts were byte-for-byte identical between the original and independently reproduced experiments:

- models/best_model.joblib
- models/initial_best_model.joblib
- models/tuned_best_model.joblib
- models/calibration.json
- data/processed/hourly_traffic.parquet
- data/processed/forecast_features.parquet
- data/processed/test_predictions.parquet

Tuned model SHA256:

`0226c1b050f3a1553eed260c0127c11e36435314446bc177c5d3031f1016b5ff`

Byte-identical results were observed on the tested machine and software environment. They are not guaranteed across different hardware or operating systems.

## 6. Reproduction Issues and Corrections

- PyTables 3.11.1 was explicitly declared as a dependency.
- The primary dataset download failed, but automatic fallback acquisition succeeded and passed SHA256 validation.
- The initial global Agg plotting backend prevented notebook image embedding.
- Notebook execution was corrected to use the Matplotlib inline backend.
- Both notebooks were re-executed successfully, restoring all 22 embedded images without retraining.
- A negative stage duration was observed during the initial run.
- Elapsed-time measurement was changed to a monotonic clock.
- The monotonic timing function passed an independent two-second validation test.
- Jupyter emitted a local TCP transport encryption warning, but notebook execution completed successfully.

The reported 333-second runtime is approximate because the initial timing mechanism exhibited a clock-related anomaly.

## 7. Safeguards

The reproduction script refuses to run when existing model artifacts are detected, preventing accidental overwrites.

Full reproduction should be performed in a fresh clone.

The original validated model remained unchanged throughout the independent reproduction experiment.

## 8. Conclusion

The experiment successfully reproduced the original data preparation, model training, hyperparameter selection, calibration, held-out test evaluation, and feature importance results.

All 16 numerical metrics comparisons passed, all seven compared artifacts were byte-identical, and all 72 regression tests passed.

The notebook display and monotonic timing corrections were independently verified. A subsequent complete end-to-end reproduction of the corrected workflow passed on December 30, 2026.

## 9. Final Corrected End-to-End Reproduction

The corrected reproduction pipeline was executed on December 30, 2026, in a fresh clone of the published GitHub repository at commit `fbb3747`.

The validation environment was isolated from the original project and previous reproduction environments, but used the same physical host.

### Execution results

| Verification | Result |
|---|---|
| Repository commit | `fbb3747` |
| Execution date | December 30, 2026 |
| Total elapsed time | 340 seconds (5 minutes 40 seconds) |
| Pipeline stages completed | 19/19 |
| Dependency compatibility | 185 packages checked |
| Dataset SHA256 verification | PASS |
| Regression tests | 72/72 passed |
| Required output artifacts | 11/11 |
| Byte-identical model and data artifacts | 7/7 |
| Notebook code cells executed | 31/31 |
| Embedded notebook figures | 22/22 |
| Notebook execution errors | 0 |
| Negative stage elapsed times | 0 |
| Process exit code | 0 |

### Reproduced model performance

| Metric | Reproduced result |
|---|---:|
| Selected model | `xgboost_log_tuned` |
| Validation WAPE | 25.284% |
| Held-out test WAPE | 31.116% |
| Relative test improvement over daily naive | 20.068% |
| P90 test planning coverage | 86.493% |

The selected model, hyperparameters, and reported evaluation metrics matched the original experiment.

### Artifact reproducibility

The following seven artifacts matched the original project byte for byte, as established by direct file comparison or SHA256 checksum equality:

- `models/best_model.joblib`
- `models/initial_best_model.joblib`
- `models/tuned_best_model.joblib`
- `models/calibration.json`
- `data/processed/hourly_traffic.parquet`
- `data/processed/forecast_features.parquet`
- `data/processed/test_predictions.parquet`

The three runtime artifacts also matched the published release checksums.

### Notebook reproduction

| Notebook | Executed code cells | Embedded figures | Errors |
|---|---:|---:|---:|
| `01_eda.ipynb` | 13/13 | 9 | 0 |
| `02_model_training.ipynb` | 18/18 | 13 | 0 |
| Total | 31/31 | 22 | 0 |

The Matplotlib inline backend correction successfully preserved all expected notebook figures during automated execution.

The monotonic timing correction produced nonnegative elapsed times for all 19 pipeline stages.

### Remaining observations and limitations

- The primary dataset download endpoint returned HTML instead of the requested dataset. Automatic fallback succeeded, and the downloaded dataset passed SHA256 verification.
- Jupyter emitted a warning concerning unencrypted local TCP kernel communication. Both notebooks completed successfully.
- Reproduction was performed in a fresh environment on the same physical host. Cross-platform and independent-machine reproducibility have not been established.
- No paid cloud resources were required.

### Final conclusion

The corrected automated reproduction pipeline passed end-to-end validation. Both previously identified reproduction issues have been resolved and verified within the complete workflow.

The original project artifacts remained unchanged.
