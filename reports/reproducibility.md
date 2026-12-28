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

The notebook display and monotonic timing corrections were independently verified. The corrected full workflow should also be tested end-to-end before final submission.
