# CoreCapacity AI — Kubernetes Deployment Verification Report

**Project:** CoreCapacity AI — Intelligent Network Traffic Forecasting and Capacity Planning
**Author:** Rolando Bancod
**Verification date:** December 29, 2026
**Deployment environment:** Local Kubernetes using kind
**Overall result:** PASS, with documented runtime limitations

---

## 1. Executive Summary

CoreCapacity AI was successfully deployed and functionally validated on a dedicated local Kubernetes cluster using kind.

The deployment includes a FastAPI inference service and a Streamlit dashboard, each running in a separate Kubernetes deployment with internal service discovery, health probes, resource requests and limits, and read-only runtime artifact mounts.

The verification demonstrated:

- Successful local Kubernetes cluster creation.
- Successful application image loading.
- Runtime artifact integrity preservation.
- Successful Kubernetes manifest validation and deployment.
- Healthy application pods and services.
- Functional API and dashboard access.
- Equivalent API responses across three deployment environments.
- Successful historical and future forecasting demonstrations.
- Correct handling of unavailable future observations.
- Documented deployment evidence and reproducible deployment instructions.

No paid cloud infrastructure was required.

## 2. Verification Objectives

The Kubernetes deployment verification was designed to establish that:

1. CoreCapacity AI can run in a Kubernetes environment.
2. Existing Docker images can be reused without an external container registry.
3. Runtime model and data artifacts remain unchanged.
4. Kubernetes service discovery supports dashboard-to-API communication.
5. Forecasting and capacity planning results remain consistent across deployment environments.
6. Application functionality can be demonstrated through screenshots and recorded verification results.
7. Reviewers have documented instructions for reproducing the deployment.

## 3. Deployment Environment

| Component | Verified configuration |
|---|---|
| Operating environment | Ubuntu 24.04 under WSL2 |
| Architecture | Linux amd64 |
| Docker | 29.6.2 |
| Docker Compose | 5.3.1 |
| kind | 0.33.0 |
| Kubernetes server | 1.37.0 |
| kubectl client | 1.36.1 |
| Kustomize | 5.8.1 |
| Container runtime | containerd 2.3.4 |
| Cluster name | corecapacity |
| Kubernetes context | kind-corecapacity |
| Namespace | corecapacity-ai |
| Cluster topology | Single control-plane node |

The dedicated cluster was created without deleting unrelated Docker resources or Kubernetes clusters.

The Kubernetes API server and application port-forwarding sessions were restricted to localhost.

## 4. Deployment Architecture

```mermaid
flowchart TD
    U[Local Browser or API Client]

    subgraph K8S["Local Kubernetes Cluster"]
        subgraph NS["Namespace: corecapacity-ai"]
            DS[Dashboard ClusterIP Service]
            DP[Streamlit Dashboard Pod]
            AS[API ClusterIP Service]
            AP[FastAPI Inference Pod]

            DS --> DP
            DP --> AS
            AS --> AP
        end

        M[Read-only Model Artifacts]
        D[Read-only Historical Traffic Data]

        AP --> M
        AP --> D
    end

    U -->|Port 8501| DS
    U -->|Port 8000| AS
```

The Streamlit dashboard communicates with the inference API through Kubernetes service discovery:

`http://corecapacity-api:8000`

Both application services use the ClusterIP service type.

External access is provided through localhost-only kubectl port forwarding.

## 5. Kubernetes Configuration

Seven YAML configuration files were created.

| Configuration file | Purpose |
|---|---|
| kind-config.template.yaml | Dedicated cluster configuration and artifact mounts |
| namespace.yaml | Application namespace |
| api-deployment.yaml | FastAPI inference deployment |
| api-service.yaml | Internal inference service |
| dashboard-deployment.yaml | Streamlit dashboard deployment |
| dashboard-service.yaml | Internal dashboard service |
| kustomization.yaml | Declarative resource management |

Kustomize renders five application resources:

- One Namespace.
- Two Deployments.
- Two Services.

The manifests were validated before application deployment.

### 5.1 Resource Management

| Component | CPU request | CPU limit | Memory request | Memory limit |
|---|---:|---:|---:|---:|
| FastAPI | 250m | 2 | 512Mi | 2Gi |
| Streamlit | 100m | 1 | 256Mi | 1Gi |

Both deployments use one replica.

The API thread configuration was adjusted to two threads to align with its Kubernetes CPU limit.

### 5.2 Health Probes

Both deployments include startup, readiness, and liveness probes.

| Probe | Period | Timeout | Failure threshold |
|---|---:|---:|---:|
| Startup | 5 seconds | 3 seconds | 60 |
| Readiness | 10 seconds | 3 seconds | 3 |
| Liveness | 30 seconds | 5 seconds | 3 |

Health endpoints:

- FastAPI: `/health`
- Streamlit: `/_stcore/health`

## 6. Container Image Verification

The application reused the images successfully built during fresh-clone Docker deployment verification.

| Image | Tag |
|---|---|
| corecapacity-api | 1.0.0 |
| corecapacity-dashboard | 1.0.0 |

Both images were loaded into the dedicated kind cluster.

The deployment uses `imagePullPolicy: Never` to ensure that Kubernetes uses the locally loaded application images.

Image verification included OCI image index digest and filesystem layer comparisons.

The corresponding Docker and Kubernetes image contents matched during verification.

No external application container registry was required.

## 7. Runtime Artifact Integrity

The inference service uses three verified runtime artifacts.

| Artifact | SHA-256 checksum |
|---|---|
| tuned_best_model.joblib | `0226c1b050f3a1553eed260c0127c11e36435314446bc177c5d3031f1016b5ff` |
| calibration.json | `e8f23afebf2100447090123f8fcdb0d7d831fd48a4d16c901eed9a55a088bd6a` |
| hourly_traffic.parquet | `cde0fa35b0feb9fb7432910b1ab6b38ff683da1643a234d796b410109e998f36` |

The checksums matched the verified original runtime artifacts.

The project directories were mounted into the kind node at:

- `/opt/corecapacity/models`
- `/opt/corecapacity/data/processed`

The corresponding API container mounts are:

- `/app/models`
- `/app/data/processed`

Both application artifact mounts are read-only.

No model retraining or runtime artifact modification was required for Kubernetes deployment.

## 8. Cluster and Application Health

The Kubernetes control-plane node reported Ready.

Both application deployments reported one available replica.

| Component | Recorded status |
|---|---|
| Kubernetes control-plane | Ready |
| FastAPI deployment | 1/1 available |
| Streamlit deployment | 1/1 available |
| FastAPI pod | Running, 1/1 ready |
| Streamlit pod | Running, 1/1 ready |
| Application pod restarts | 0 |
| API service | ClusterIP, port 8000 |
| Dashboard service | ClusterIP, port 8501 |

The recorded deployment status showed both application pods healthy after approximately 69 minutes of operation.

A subsequent screenshot showed both pods still running with zero restarts after approximately 78 minutes.

![Kubernetes deployment status](evidence/kubernetes/screenshots/01-kubernetes-deployment.png)

### 8.1 API Health

The API returned:

```json
{
  "status": "healthy",
  "model_loaded": true,
  "model": "xgboost_log_tuned",
  "institutions": 10,
  "forecast_horizon_hours": 24
}
```

### 8.2 Dashboard Health

The Streamlit health endpoint returned:

```text
ok
```

### 8.3 Local Application Access

| Interface | URL |
|---|---|
| Streamlit dashboard | http://127.0.0.1:8501 |
| FastAPI Swagger UI | http://127.0.0.1:8000/docs |
| API health | http://127.0.0.1:8000/health |
| Dashboard health | http://127.0.0.1:8501/_stcore/health |

These endpoints are available locally while their respective port-forwarding sessions are active.

They are not publicly hosted endpoints.

![FastAPI Swagger UI](evidence/kubernetes/screenshots/02-api-swagger.png)

## 9. Cross-Environment API Equivalence

The same example forecast request was evaluated across three environments:

1. Original Docker Compose deployment.
2. Fresh-clone reviewer Docker Compose deployment.
3. Local Kubernetes deployment.

The example request used:

```json
{
  "id_institution": 2,
  "forecast_origin": "2026-02-01T11:00:00Z",
  "capacity_mbps": 250,
  "planning_quantile": "p90"
}
```

Two API endpoints were compared:

- POST `/forecast`
- POST `/historical-comparison`

### 9.1 Equivalence Results

| Verification | Result |
|---|---|
| Forecast: Original Docker vs. Reviewer Docker | PASS |
| Forecast: Original Docker vs. Kubernetes | PASS |
| Forecast: Reviewer Docker vs. Kubernetes | PASS |
| Forecast: 24 hourly records returned | PASS |
| Historical comparison: Original Docker vs. Reviewer Docker | PASS |
| Historical comparison: Original Docker vs. Kubernetes | PASS |
| Historical comparison: Reviewer Docker vs. Kubernetes | PASS |
| Historical comparison: 24 hourly records returned | PASS |

**Total: 8/8 equivalence checks passed.**

The selected API responses were identical across the three tested deployment environments.

This establishes cross-environment consistency for the selected example request. It does not establish equivalence for every possible input.

Recorded evidence: [API equivalence results](evidence/kubernetes/api-equivalence-results.txt).

## 10. Historical Forecast Scenario

The historical scenario used Institution 2, a forecast origin of February 1, 2026 at 11:00 UTC, provisioned capacity of 250 Mbps, and the P90 planning margin.

### 10.1 Forecast Results

| Metric | Result |
|---|---:|
| Forecast horizon | 24 hours |
| Peak point forecast | 94.09 Mbps |
| Peak planning demand | 204.01 Mbps |
| Peak planning utilization | 81.60% |
| Recommended capacity | 292 Mbps |
| Additional capacity | 42 Mbps |
| Normal hours | 19 |
| Warning hours | 5 |
| Critical hours | 0 |
| Overall capacity status | Warning |

![Historical forecast](evidence/kubernetes/screenshots/03-historical-forecast.png)

### 10.2 Capacity Risk

The dashboard correctly displayed normal and warning utilization classifications.

![Historical capacity risk](evidence/kubernetes/screenshots/04-historical-capacity-risk.png)

### 10.3 Input Data Quality

| Historical input window | Observed coverage |
|---|---:|
| Previous 24 hours | 100.00% |
| Previous 168 hours | 100.00% |

![Data quality](evidence/kubernetes/screenshots/05-data-quality.png)

### 10.4 Model Performance

The dashboard correctly displayed the previously evaluated model performance metrics.

| Metric | Result |
|---|---:|
| Validation WAPE | 25.28% |
| Validation MAE | 23.00 Mbps |
| Validation RMSE | 44.64 Mbps |
| Held-out test WAPE | 31.12% |
| Relative improvement over daily naive baseline | 20.07% |
| P90 empirical test coverage | 86.49% |

![Model performance](evidence/kubernetes/screenshots/06-model-performance.png)

These metrics describe the established validation and held-out test evaluations, rather than a new model evaluation performed during deployment.

## 11. Historical Comparison Verification

The historical comparison workflow successfully retrieved actual observations for all 24 forecast hours.

| Metric | Result |
|---|---:|
| Observed hours | 24/24 |
| MAE | 17.99 Mbps |
| RMSE | 19.19 Mbps |
| WAPE | 41.95% |
| Planning coverage | 100.00% |
| Forecast bias | 31.02% |
| Actual peak traffic | 92.35 Mbps |
| Actual peak utilization | 36.94% |
| Actual over-capacity hours | 0 |

![Historical evaluation](evidence/kubernetes/screenshots/07-historical-evaluation.png)

The actual-versus-forecast visualization and hourly forecast error chart rendered successfully.

![Actual versus forecast](evidence/kubernetes/screenshots/08-actual-vs-forecast.png)

The hourly comparison table displayed forecast values, observed traffic, errors, utilization, and capacity classifications.

![Hourly comparison table](evidence/kubernetes/screenshots/09-historical-comparison-table.png)

The historical comparison workflow supports CSV and JSON downloads.

The 100% planning coverage result applies only to this selected historical example. It should not be interpreted as guaranteed future coverage.

## 12. Future Forecast Scenario

The future scenario used the last available historical forecast origin:

- Institution: 2
- Forecast origin: June 30, 2026 at 21:00 UTC
- Provisioned capacity: 250 Mbps
- Planning safety margin: P90

### 12.1 Forecast Results

| Metric | Result |
|---|---:|
| Peak point forecast | 216.13 Mbps |
| Peak planning demand | 326.05 Mbps |
| Peak planning utilization | 130.42% |
| Recommended capacity | 466 Mbps |
| Additional capacity | 216 Mbps |
| Normal hours | 0 |
| Warning hours | 0 |
| Critical hours | 24 |
| Overall capacity status | Critical |

![Future forecast](evidence/kubernetes/screenshots/10-future-forecast.png)

The capacity risk visualization correctly classified all 24 forecast hours as critical.

![Future capacity risk](evidence/kubernetes/screenshots/11-future-capacity-risk.png)

### 12.2 Unavailable Actual Observations

The future forecast extends beyond the available historical dataset.

The application correctly reported:

- Zero observed actual hours out of 24.
- Unavailable historical accuracy metrics.
- Unavailable actual peak traffic and utilization.
- Unavailable actual over-capacity statistics.

![Unavailable future actuals](evidence/kubernetes/screenshots/12-future-unavailable-actuals.png)

The application did not substitute zero-valued actual observations or report misleading accuracy metrics.

This scenario demonstrates forecasting beyond the dataset boundary, not live forecasting from current network telemetry.

## 13. Known Runtime Limitation

An intermittent ASGI exception was observed during dashboard operation:

```text
RuntimeError: Expected ASGI message
'http.response.start', but got
'http.response.body'.
```

The traceback involves Streamlit, Starlette static file serving, GZip middleware, and Uvicorn's httptools implementation.

The same exception was previously observed during Docker Compose verification.

Two occurrences were recorded during Kubernetes verification.

No functional impact was observed during the tested application workflows.

Both application pods remained healthy with zero restarts during the recorded verification period.

The exact root cause has not been established.

The verified dependency versions were retained rather than introducing an unvalidated dependency change.

This issue remains an open runtime limitation requiring investigation before production deployment.

## 14. Deployment Evidence

The repository contains the following recorded evidence:

| Evidence file | Description |
|---|---|
| [nodes.txt](evidence/kubernetes/nodes.txt) | Kubernetes node status |
| [deployment-status.txt](evidence/kubernetes/deployment-status.txt) | Deployments, pods, and services |
| [api-health.json](evidence/kubernetes/api-health.json) | API health response |
| [dashboard-health.txt](evidence/kubernetes/dashboard-health.txt) | Dashboard health response |
| [api-equivalence-results.txt](evidence/kubernetes/api-equivalence-results.txt) | Eight cross-environment equivalence checks |

The screenshot collection contains twelve images documenting the Kubernetes deployment, API documentation, historical forecast, capacity risk, data quality, model performance, historical evaluation, and future forecast behavior.

See the [complete screenshot collection](evidence/kubernetes/screenshots/).

## 15. Verification Summary

| Verification area | Result |
|---|---|
| Dedicated Kubernetes cluster | PASS |
| Container image loading and verification | PASS |
| Runtime artifact integrity | PASS |
| Read-only artifact mounting | PASS |
| Kubernetes manifest validation | PASS |
| Application deployment | PASS |
| Pod readiness and health | PASS |
| Internal service discovery | PASS |
| Local application access | PASS |
| Cross-environment API equivalence | PASS — 8/8 |
| Historical forecast workflow | PASS |
| Historical comparison workflow | PASS |
| Future forecast workflow | PASS |
| Unavailable actual observation handling | PASS |
| Deployment evidence collection | PASS |
| Deployment documentation | PASS |
| Production runtime readiness | Not established |

The functional deployment verification passed.

The intermittent dashboard ASGI exception remains an unresolved limitation.

## 16. Reproducibility and Deployment Scope

The Kubernetes deployment instructions are available in the [Kubernetes deployment guide](../k8s/README.md).

The guide consolidates the commands and configuration used during verification.

The deployment was validated on the same physical host used for the original and fresh-clone Docker Compose environments.

An independent deployment on a separate machine has not been performed.

The consolidated reviewer guide has not yet been independently executed from beginning to end.

The deployment demonstrates local Kubernetes orchestration rather than a publicly hosted production cloud service.

Current production limitations include:

- Single-node Kubernetes cluster.
- Single application replicas.
- Local HostPath artifact storage.
- No public ingress.
- No production authentication or TLS.
- No high-availability configuration.
- No horizontal autoscaling.
- No live network telemetry integration.
- Unresolved intermittent dashboard ASGI exception.

## 17. Conclusion

CoreCapacity AI was successfully deployed and functionally validated on a dedicated local Kubernetes cluster.

The verification established consistent inference behavior across the original Docker Compose, fresh-clone Docker Compose, and local Kubernetes environments for the selected API request.

The application successfully demonstrated historical forecasting, capacity risk assessment, historical evaluation, and future forecasting with unavailable actual observations.

The deployment manifests, verification results, screenshots, and deployment instructions provide supporting evidence for the Machine Learning Zoomcamp deployment and reproducibility requirements.

No paid cloud infrastructure was required.

## 18. Related Documentation

- [Project README](../README.md)
- [Kubernetes deployment guide](../k8s/README.md)
- [Docker deployment verification](deployment_verification.md)
- [Reproducibility report](reproducibility.md)
- [Runtime artifact documentation](../ARTIFACTS.md)
- [Dataset attribution and licensing](../DATA_LICENSE.md)
- [Project license](../LICENSE)

---

**Author:** Rolando Bancod

**Project:** CoreCapacity AI — Machine Learning Zoomcamp Capstone Project, 2026.

**Repository:** https://github.com/robanc/corecapacity-ai
