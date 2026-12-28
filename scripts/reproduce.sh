#!/usr/bin/env bash

# CoreCapacity AI - Full experiment reproduction
# ML Zoomcamp Capstone Project

set -Eeuo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

# Protect previously generated models.
for artifact in \
    models/best_model.joblib \
    models/initial_best_model.joblib \
    models/tuned_best_model.joblib \
    models/calibration.json
do
    if [[ -e "$artifact" ]]; then
        echo "ERROR: Existing artifact detected: $artifact"
        echo "Run reproduction in a fresh repository clone."
        exit 1
    fi
done

if ! command -v uv >/dev/null 2>&1; then
    echo "ERROR: uv is required."
    echo "Installation: https://docs.astral.sh/uv/"
    exit 1
fi

mkdir -p \
    data/raw \
    data/processed \
    models \
    reports/metrics \
    reports/figures \
    reports/logs

RUN_ID="$(date -u +%Y%m%dT%H%M%SZ)"
LOG_FILE="$ROOT/reports/logs/reproduce-${RUN_ID}.log"

exec > >(tee -a "$LOG_FILE") 2>&1

monotonic_seconds() {
    python3 -c 'import time; print(int(time.monotonic()))'
}

START_TIME=$(monotonic_seconds)
CURRENT_STEP="Initialization"

trap 'rc=$?; echo "FAILED: $CURRENT_STEP (exit $rc)"; echo "Log: $LOG_FILE"; exit "$rc"' ERR

export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=4
export OPENBLAS_NUM_THREADS=4
export MKL_NUM_THREADS=4

run_step() {
    CURRENT_STEP="$1"
    shift

    local step_start=$(monotonic_seconds)

    echo
    echo "=================================================="
    echo "$CURRENT_STEP"
    echo "Started: $(date -u +%FT%TZ)"
    echo "=================================================="

    "$@"

    echo "Completed: $CURRENT_STEP"
    echo "Elapsed: $(( $(monotonic_seconds) - step_start )) seconds"
}

echo "CoreCapacity AI - Full Reproduction"
echo "Project directory: $ROOT"
echo "Run ID: $RUN_ID"
echo "Git commit: $(git rev-parse HEAD)"
echo "uv version: $(uv --version)"
echo "Log file: $LOG_FILE"

run_step "01 - Environment setup" \
    uv sync --locked --python 3.12

run_step "02 - Dependency validation" \
    uv pip check

RAW_FILE="data/raw/tszoo/databases/CESNET-TimeSeries26/CESNET-TimeSeries26-institutions-1_hour.h5"

if [[ ! -f "$RAW_FILE" ]]; then
    run_step "03 - Dataset acquisition" \
        uv run --locked python src/ingest.py
else
    echo "03 - Existing raw dataset found."
    echo "Skipping download; checksum verification follows."
fi

verify_dataset() {
    uv run --locked python - <<'PY'
from pathlib import Path
import hashlib
import yaml

cfg = yaml.safe_load(
    Path("config/config.yaml").read_text()
)

files = list(
    Path(cfg["dataset"]["raw_dir"]).rglob(
        "CESNET-TimeSeries26-institutions-1_hour.h5"
    )
)

if len(files) != 1:
    raise RuntimeError(
        f"Expected one source dataset, found {len(files)}"
    )

path = files[0]

with path.open("rb") as f:
    actual = hashlib.file_digest(f, "sha256").hexdigest()

expected = cfg["dataset"]["sha256"]

print("Dataset:", path)
print("Expected SHA256:", expected)
print("Actual SHA256:  ", actual)

if actual != expected:
    raise RuntimeError("Dataset checksum mismatch")

print("Dataset integrity: PASS")
PY
}

run_step "04 - Dataset integrity verification" \
    verify_dataset

run_step "05 - Data preparation" \
    uv run --locked python src/prepare.py

run_step "06 - Generate EDA notebook" \
    uv run --locked python src/create_eda_notebook.py

run_step "07 - Execute EDA notebook" \
    env MPLBACKEND=module://matplotlib_inline.backend_inline uv run --locked jupyter nbconvert \
        --to notebook \
        --execute \
        --inplace \
        --ExecutePreprocessor.timeout=600 \
        --ExecutePreprocessor.kernel_name=python3 \
        notebooks/01_eda.ipynb

run_step "08 - Baseline forecasts" \
    uv run --locked python src/baseline.py

run_step "09 - Feature engineering" \
    uv run --locked python src/features.py

run_step "10 - Initial model training" \
    uv run --locked python train.py

run_step "11 - Preserve initial best model" \
    cp models/best_model.joblib \
       models/initial_best_model.joblib

run_step "12 - Hyperparameter tuning" \
    uv run --locked python src/tune.py

run_step "13 - Planning margin calibration" \
    uv run --locked python src/calibrate.py

run_step "14 - Final test evaluation" \
    uv run --locked python src/evaluate.py

run_step "15 - Feature importance analysis" \
    uv run --locked python src/feature_importance.py

run_step "16 - Generate model notebook" \
    uv run --locked python src/create_model_notebook.py

run_step "17 - Execute model notebook" \
    env MPLBACKEND=module://matplotlib_inline.backend_inline uv run --locked jupyter nbconvert \
        --to notebook \
        --execute \
        --inplace \
        --ExecutePreprocessor.timeout=600 \
        --ExecutePreprocessor.kernel_name=python3 \
        notebooks/02_model_training.ipynb

run_step "18 - Regression testing" \
    uv run --locked pytest tests/ -q

verify_outputs() {
    local artifact

    for artifact in \
        models/best_model.joblib \
        models/initial_best_model.joblib \
        models/tuned_best_model.joblib \
        models/calibration.json \
        data/processed/hourly_traffic.parquet \
        data/processed/forecast_features.parquet \
        data/processed/test_predictions.parquet \
        reports/metrics/test_metadata.json \
        reports/metrics/feature_importance_metadata.json \
        notebooks/01_eda.ipynb \
        notebooks/02_model_training.ipynb
    do
        if [[ ! -s "$artifact" ]]; then
            echo "Missing or empty artifact: $artifact"
            return 1
        fi

        echo "PASS: $artifact"
    done

    echo
    echo "Runtime artifact checksums:"

    sha256sum \
        models/tuned_best_model.joblib \
        models/calibration.json \
        data/processed/hourly_traffic.parquet
}

run_step "19 - Verify generated artifacts" \
    verify_outputs

TOTAL_SECONDS=$(( $(monotonic_seconds) - START_TIME ))

echo
echo "=================================================="
echo "REPRODUCTION COMPLETED SUCCESSFULLY"
echo "=================================================="
echo "Total elapsed seconds: $TOTAL_SECONDS"
echo "Total elapsed minutes: $((TOTAL_SECONDS / 60))"
echo "Completed: $(date -u +%FT%TZ)"
echo "Execution log: $LOG_FILE"
echo
echo "Next: docker compose up --build -d --wait"

