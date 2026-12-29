# Fresh-Clone Docker Deployment Verification

## 1. Executive Summary

CoreCapacity AI was successfully deployed from a clean clone of the public GitHub v1.0.0 release on December 29, 2026.

The verification demonstrated that reviewers can obtain the published runtime artifacts, build the container images, deploy the FastAPI and Streamlit services, and reproduce the original forecast and historical comparison responses without retraining the model.

**Overall result: PASS with documented runtime caveat.**

## 2. Verification Environment

| Component | Configuration |
|---|---|
| Operating environment | Windows with WSL2 Ubuntu 24.04 |
| Architecture | Linux AMD64 |
| Docker Desktop | 4.83.0 |
| Docker Engine | 29.6.2 |
| Docker Compose | 5.3.1 |
| Release | v1.0.0 |
| Release commit | bcb9d03 |
| Repository | https://github.com/robanc/corecapacity-ai |
| Deployment type | Local Docker Compose |

The reviewer repository was cloned into a separate directory. Verification was performed on the same host and Docker Engine as the original development environment, not on an independent physical machine.

No paid cloud infrastructure was provisioned.

## 3. Runtime Artifact Verification

The runtime artifacts were downloaded from the public GitHub release using the provided artifact installer.

All three runtime files matched the original development artifacts by SHA-256 checksum.

| Artifact | SHA-256 verification |
|---|---|
| Tuned XGBoost model | PASS |
| Calibration parameters | PASS |
| Hourly traffic dataset | PASS |

Container inspection confirmed that all three artifacts were mounted from the reviewer repository in read-only mode.

## 4. Docker Image Build Verification

Both API and dashboard images were rebuilt without using cached build layers.

The initial parallel build encountered a Python package download timeout from files.pythonhosted.org during dashboard dependency installation.

The build was retried separately for each service and completed successfully.

No dependency version changes were required.

The rebuilt image identifiers differed from the original image identifiers, while application behavior remained identical for the tested requests.

This establishes functional deployment reproducibility rather than byte-identical container image reproducibility.

## 5. Container Deployment

The original deployment was stopped before starting the reviewer deployment to avoid container name and port conflicts.

The reviewer deployment was started using:

```bash
docker compose up -d --no-build --wait --wait-timeout 180
```

| Service | Endpoint | Result |
|---|---|---|
| FastAPI | http://localhost:8000 | Healthy |
| Swagger documentation | http://localhost:8000/docs | Accessible |
| Streamlit | http://localhost:8501 | Healthy |

The deployment command returned exit code 0.

## 6. API Response Reproducibility

The original and reviewer deployments were tested using the same request:

```json
{
  "id_institution": 2,
  "forecast_origin": "2026-02-01T11:00:00Z",
  "capacity_mbps": 250,
  "planning_quantile": "p90"
}
```

| Endpoint | Byte-identical response | JSON equality |
|---|---|---|
| POST /forecast | PASS | PASS |
| POST /historical-comparison | PASS | PASS |

Both endpoint responses matched the original deployment exactly, including SHA-256 checksums.

Forecast response SHA-256:

`f2401270e8cf1fbd96bcf08baca8017ec6ed4195437ea0ed503a3532933462f6`

Historical comparison response SHA-256:

`4380561999a57708b682f8bf42c45f83f9d2f3dca7ebea89eb4bc977ec2b6411`

## 7. Dashboard Functional Verification

All five dashboard tabs were successfully exercised.

| Dashboard tab | Result |
|---|---|
| Traffic forecast | PASS |
| Capacity risk | PASS |
| Data quality | PASS |
| Model performance | PASS |
| Historical comparison | PASS |

Two forecast scenarios were validated using Institution 2, a provisioned capacity of 250 Mbps, and the P90 planning margin.

| Metric | Historical scenario | Future scenario |
|---|---:|---:|
| Forecast origin | 2026-02-01 11:00 UTC | 2026-06-30 21:00 UTC |
| Peak point forecast | 94.09 Mbps | 216.13 Mbps |
| Peak planning demand | 204.01 Mbps | 326.05 Mbps |
| Peak planning utilization | 81.60% | 130.42% |
| Recommended capacity | 292 Mbps | 466 Mbps |
| Additional capacity | 42 Mbps | 216 Mbps |
| Normal hours | 19 | 0 |
| Warning hours | 5 | 0 |
| Critical hours | 0 | 24 |
| Overall status | Warning | Critical |
| Observed hours | 24/24 | 0/24 |
| Historical WAPE | 41.95% | N/A |
| Historical planning coverage | 100% | N/A |

The future scenario extends beyond the dataset's final observation. It is a demonstration of forecasting without subsequently available actual measurements, not live network monitoring.

## 8. Export Verification

CSV and JSON exports were validated for both forecast scenarios.

Each export contained 24 hourly records and 11 comparison fields.

The future scenario correctly preserved missing actual measurements and unavailable accuracy metrics rather than replacing them with zero.

Both CSV and JSON export formats were consistent for the tested scenarios.

## 9. Final Health and Stability Verification

After 42 minutes of operation:

| Health check | Result |
|---|---|
| API container status | Running and healthy |
| Dashboard container status | Running and healthy |
| API restart count | 0 |
| Dashboard restart count | 0 |
| Model loaded | True |
| Selected model | xgboost_log_tuned |
| Supported institutions | 10 |
| Forecast horizon | 24 hours |
| API health endpoint | PASS |
| Dashboard health endpoint | PASS |
| Reviewer Git working tree | Clean |

## 10. Known Runtime Issue

One intermittent Streamlit ASGI exception was observed during the reviewer deployment:

```text
RuntimeError: Expected ASGI message 'http.response.start',
but got 'http.response.body'.
```

The traceback involved Streamlit static file handling, Starlette compression middleware, and Uvicorn's httptools HTTP implementation.

A similar exception was previously observed in the original deployment.

The exact root cause has not been established.

Observed behavior:

- Both containers remained healthy.
- Neither container restarted.
- API forecast and historical comparison requests succeeded.
- Dashboard interactions and export operations succeeded.
- The exception count remained unchanged at one during the final health verification.

The issue is classified as a known, non-blocking runtime caveat for the demonstrated functionality. It remains unresolved and requires further investigation before production deployment.

The validated dependency versions were retained to avoid introducing untested changes.

## 11. Deployment Evidence

The verification collected the following evidence:

- Original and reviewer Docker image identifiers.
- Initial failed build log and subsequent build logs.
- Original and reviewer forecast responses.
- Original and reviewer historical comparison responses.
- Container status output.
- Timestamped runtime logs.
- Dashboard screenshots covering all five tabs.
- Historical and future scenario CSV and JSON exports.

Raw verification logs were retained locally. Selected screenshots will be included in the project documentation.

## 12. Conclusion

CoreCapacity AI successfully demonstrated functional deployment reproducibility from a public release using Docker Compose.

The published runtime artifacts, container build configuration, API service, dashboard, and export functionality were validated without retraining the model.

Both tested API responses were byte-identical to the original deployment.

The verification was completed on the same host using an isolated repository clone. The intermittent Streamlit ASGI exception remains a documented limitation.

**Final assessment: PASS with documented caveat.**

The project is ready to proceed to local Kubernetes deployment verification.
