# CoreCapacity AI — Local Kubernetes Deployment

This guide describes how to deploy CoreCapacity AI on a local Kubernetes cluster using kind (Kubernetes in Docker).

The deployment demonstrates container orchestration, internal service discovery, resource management, health probes, read-only artifact mounting, and application validation without requiring paid cloud infrastructure.

## 1. Deployment Architecture

```mermaid
flowchart TD
    U[Local Browser or API Client]
    PF1[Port Forward 8501]
    PF2[Port Forward 8000]

    subgraph K8S["kind-corecapacity Kubernetes Cluster"]
        subgraph NS["Namespace: corecapacity-ai"]
            DS[Dashboard ClusterIP Service]
            DP[Streamlit Dashboard Pod]
            AS[API ClusterIP Service]
            AP[FastAPI Inference Pod]

            DS --> DP
            DP --> AS
            AS --> AP
        end

        M[Read-only Model and Calibration]
        D[Read-only Historical Traffic Data]

        AP --> M
        AP --> D
    end

    U --> PF1 --> DS
    U --> PF2 --> AS
```

The deployment consists of:

- One dedicated kind control-plane node.
- One FastAPI inference deployment.
- One Streamlit dashboard deployment.
- Two internal ClusterIP services.
- Read-only runtime artifact mounts.
- Startup, readiness, and liveness probes.
- CPU and memory requests and limits.
- Localhost-only port forwarding.

The dashboard communicates with the API through Kubernetes service discovery at `http://corecapacity-api:8000`.

## 2. Prerequisites

The following environment was used for deployment verification:

| Component | Verified version |
|---|---|
| Operating environment | Ubuntu 24.04 under WSL2 |
| Architecture | Linux amd64 |
| Docker | 29.6.2 |
| Docker Compose | 5.3.1 |
| kind | 0.33.0 |
| Kubernetes | 1.37.0 |
| kubectl | 1.36.1 |
| Kustomize | 5.8.1 |
| Container runtime | containerd 2.3.4 |

Additional requirements:

- Git
- Python 3
- curl
- sha256sum
- A running Docker engine
- Sufficient local CPU, memory, and disk space
- Available local ports 8000 and 8501

A development environment with approximately 8 GB of available system memory is recommended. This is a practical recommendation rather than a measured minimum requirement.

Official installation references:

- Docker: https://docs.docker.com/get-docker/
- kind: https://kind.sigs.k8s.io/docs/user/quick-start/
- kubectl: https://kubernetes.io/docs/tasks/tools/

Verify the installed tools:

```bash
docker version
docker compose version
kind version
kubectl version --client
```

## 3. Clone the Repository

```bash
git clone https://github.com/robanc/corecapacity-ai.git
cd corecapacity-ai
```

Use the main branch for the Kubernetes deployment configuration.

The v1.0.0 release provides the verified runtime artifacts.

## 4. Download Runtime Artifacts

For a fresh clone, download the published runtime artifacts:

```bash
bash scripts/download_artifacts.sh
```

The installer verifies the archive checksum and individual artifact checksums before installing the runtime files.

The following files are required:

```text
models/tuned_best_model.joblib
models/calibration.json
data/processed/hourly_traffic.parquet
```

If these files already exist, the installer refuses to overwrite them. Existing artifacts can be verified instead.

```bash
sha256sum \
  models/tuned_best_model.joblib \
  models/calibration.json \
  data/processed/hourly_traffic.parquet
```

Expected checksums:

```text
0226c1b050f3a1553eed260c0127c11e36435314446bc177c5d3031f1016b5ff  models/tuned_best_model.joblib
e8f23afebf2100447090123f8fcdb0d7d831fd48a4d16c901eed9a55a088bd6a  models/calibration.json
cde0fa35b0feb9fb7432910b1ab6b38ff683da1643a234d796b410109e998f36  data/processed/hourly_traffic.parquet
```

Runtime release:

https://github.com/robanc/corecapacity-ai/releases/tag/v1.0.0

See [ARTIFACTS.md](../ARTIFACTS.md) and [DATA_LICENSE.md](../DATA_LICENSE.md) for artifact distribution, integrity, attribution, and licensing information.

Only load trusted model artifacts. Joblib model files must not be loaded from untrusted sources.

## 5. Prepare Container Images

Build the API and dashboard images from the repository root:

```bash
docker compose build
```

Verify the required image tags:

```bash
docker image ls corecapacity-api
docker image ls corecapacity-dashboard
```

Expected images:

```text
corecapacity-api:1.0.0
corecapacity-dashboard:1.0.0
```

The Kubernetes deployment uses these locally built images with `imagePullPolicy: Never`.

No external container registry is required.

If CoreCapacity AI is already running through Docker Compose, stop that deployment before using the same local ports for Kubernetes:

```bash
docker compose down
```

Do not remove unrelated containers, images, volumes, or Kubernetes clusters.

## 6. Create the Dedicated kind Cluster

### 6.1 Generate the Cluster Configuration

The repository includes a portable cluster configuration template:

```text
k8s/kind-config.template.yaml
```

From the repository root, generate a temporary configuration containing the absolute project path:

```bash
export KIND_CONFIG="$(mktemp --suffix=.yaml)"
```

```bash
python3 - <<'PY'
import os
from pathlib import Path

root = Path.cwd().resolve()
template = Path("k8s/kind-config.template.yaml").read_text()

config = template.replace(
    "__PROJECT_ROOT__",
    root.as_posix()
)

Path(os.environ["KIND_CONFIG"]).write_text(config)

print("Generated:", os.environ["KIND_CONFIG"])
PY
```

Verify the generated configuration:

```bash
cat "$KIND_CONFIG"
```

The configuration mounts the project's model and processed data directories into the kind node as read-only directories.

### 6.2 Create the Cluster

Check for existing clusters:

```bash
kind get clusters
```

If a cluster named `corecapacity` already exists, do not create or delete it automatically. Verify that it belongs to this project and has the required mounts.

For a new deployment, use the node image verified during testing:

```bash
export KIND_NODE_IMAGE="kindest/node@sha256:a1ed56cfb0e7b93589bdf97c8cd566405a265939e3620fc4f5de89adff580ae5"
```

```bash
kind create cluster \
  --name corecapacity \
  --image "$KIND_NODE_IMAGE" \
  --config "$KIND_CONFIG" \
  --wait 300s
```

The generated configuration can be removed after successful cluster creation:

```bash
rm -f "$KIND_CONFIG"
```

### 6.3 Verify Cluster Health

```bash
kubectl --context kind-corecapacity get nodes
```

```bash
kubectl --context kind-corecapacity get pods -A
```

The control-plane node should report `Ready`, and the Kubernetes system pods should become healthy.

All subsequent kubectl commands explicitly specify the `kind-corecapacity` context to avoid accidentally modifying another cluster.

## 7. Load Application Images

Load the locally built images into the dedicated kind cluster:

```bash
kind load docker-image \
  corecapacity-api:1.0.0 \
  --name corecapacity
```

```bash
kind load docker-image \
  corecapacity-dashboard:1.0.0 \
  --name corecapacity
```

Verify image availability:

```bash
docker exec corecapacity-control-plane \
  crictl images | grep corecapacity
```

Both application images should be listed.

Docker image identifiers and CRI image identifiers may differ because they can refer to different OCI objects, such as an image index and an image configuration.

Inspect the containerd image index digests when comparing image identity:

```bash
docker exec corecapacity-control-plane \
  ctr -n k8s.io images ls | grep corecapacity
```

During deployment verification, both OCI image index digests and filesystem layer lists matched the corresponding Docker images.

## 8. Verify Runtime Artifact Mounts

```bash
docker exec corecapacity-control-plane \
  sha256sum \
  /opt/corecapacity/models/tuned_best_model.joblib \
  /opt/corecapacity/models/calibration.json \
  /opt/corecapacity/data/processed/hourly_traffic.parquet
```

The checksums should match those listed in Section 4.

Verify that the host mounts are read-only:

```bash
docker inspect corecapacity-control-plane \
  --format '{{range .Mounts}}{{println .Destination "RW=" .RW}}{{end}}'
```

Expected application mount properties:

```text
/opt/corecapacity/models RW= false
/opt/corecapacity/data/processed RW= false
```

## 9. Kubernetes Manifests

The deployment configuration is organized as follows:

```text
k8s/
├── README.md
├── kind-config.template.yaml
├── namespace.yaml
├── api-deployment.yaml
├── api-service.yaml
├── dashboard-deployment.yaml
├── dashboard-service.yaml
└── kustomization.yaml
```

Kustomize renders five Kubernetes resources:

- One Namespace.
- Two Deployments.
- Two Services.

Render the manifests:

```bash
kubectl kustomize k8s
```

### 9.1 Resource Configuration

| Component | CPU request | CPU limit | Memory request | Memory limit |
|---|---:|---:|---:|---:|
| FastAPI | 250m | 2 | 512Mi | 2Gi |
| Streamlit | 100m | 1 | 256Mi | 1Gi |

The API uses two threads for OpenMP, OpenBLAS, and MKL to align with its CPU limit.

Both deployments use one replica.

### 9.2 Health Probes

| Probe | Period | Timeout | Failure threshold |
|---|---:|---:|---:|
| Startup | 5 seconds | 3 seconds | 60 |
| Readiness | 10 seconds | 3 seconds | 3 |
| Liveness | 30 seconds | 5 seconds | 3 |

Health endpoints:

- API: `/health`
- Dashboard: `/_stcore/health`

Startup probes allow additional initialization time before readiness and liveness checks take effect.

## 10. Deploy the Application

Create the namespace:

```bash
kubectl --context kind-corecapacity \
  apply -f k8s/namespace.yaml
```

Validate the rendered manifests against the Kubernetes API server:

```bash
kubectl --context kind-corecapacity \
  apply --dry-run=server -k k8s
```

Deploy the application:

```bash
kubectl --context kind-corecapacity \
  apply -k k8s
```

Wait for the API deployment:

```bash
kubectl --context kind-corecapacity \
  -n corecapacity-ai \
  rollout status deployment/corecapacity-api \
  --timeout=300s
```

Wait for the dashboard deployment:

```bash
kubectl --context kind-corecapacity \
  -n corecapacity-ai \
  rollout status deployment/corecapacity-dashboard \
  --timeout=300s
```

Verify deployments, pods, and services:

```bash
kubectl --context kind-corecapacity \
  -n corecapacity-ai \
  get deployments,pods,services -o wide
```

Expected results:

- Both deployments available with one replica each.
- Both application pods running and ready.
- API service exposed internally on port 8000.
- Dashboard service exposed internally on port 8501.
- No external service IP addresses.

## 11. Access the Application

Open two separate terminals.

### Terminal 1 — API Port Forwarding

```bash
kubectl --context kind-corecapacity \
  -n corecapacity-ai \
  port-forward --address 127.0.0.1 \
  service/corecapacity-api 8000:8000
```

### Terminal 2 — Dashboard Port Forwarding

```bash
kubectl --context kind-corecapacity \
  -n corecapacity-ai \
  port-forward --address 127.0.0.1 \
  service/corecapacity-dashboard 8501:8501
```

Keep both terminals running while using the application.

| Interface | Local URL |
|---|---|
| Streamlit dashboard | http://127.0.0.1:8501 |
| FastAPI Swagger UI | http://127.0.0.1:8000/docs |
| API health | http://127.0.0.1:8000/health |
| Dashboard health | http://127.0.0.1:8501/_stcore/health |

These URLs are local to the machine running the port-forwarding commands. They are not publicly hosted endpoints.

## 12. Application Validation

### 12.1 Health Checks

From a third terminal:

```bash
curl -fsS http://127.0.0.1:8000/health
```

Expected API response:

```json
{
  "status": "healthy",
  "model_loaded": true,
  "model": "xgboost_log_tuned",
  "institutions": 10,
  "forecast_horizon_hours": 24
}
```

Check the dashboard:

```bash
curl -fsS http://127.0.0.1:8501/_stcore/health
```

Expected response:

```text
ok
```

### 12.2 Forecast API

From the repository root:

```bash
curl -fsS --max-time 60 \
  -X POST http://127.0.0.1:8000/forecast \
  -H "Content-Type: application/json" \
  --data-binary @examples/forecast_request.json \
  | python3 -m json.tool
```

The example request uses:

```json
{
  "id_institution": 2,
  "forecast_origin": "2026-02-01T11:00:00Z",
  "capacity_mbps": 250,
  "planning_quantile": "p90"
}
```

Expected forecast summary:

| Metric | Expected result |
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

### 12.3 Historical Comparison API

```bash
curl -fsS --max-time 60 \
  -X POST http://127.0.0.1:8000/historical-comparison \
  -H "Content-Type: application/json" \
  --data-binary @examples/forecast_request.json \
  | python3 -m json.tool
```

Expected historical evaluation:

| Metric | Expected result |
|---|---:|
| Observed hours | 24/24 |
| MAE | 17.99 Mbps |
| RMSE | 19.19 Mbps |
| WAPE | 41.95% |
| Planning coverage | 100.00% |
| Forecast bias | 31.02% |

These historical evaluation metrics describe the selected 24-hour example, not the overall held-out test dataset.

### 12.4 Cross-Environment Equivalence

The forecast and historical comparison responses were compared across:

1. Original Docker Compose deployment.
2. Fresh-clone Docker Compose deployment.
3. Local Kubernetes deployment.

Both endpoint responses were byte-identical across all three environments for the selected example request.

All eight equivalence checks passed.

Evidence: [API equivalence results](../reports/evidence/kubernetes/api-equivalence-results.txt).

## 13. Dashboard Demonstration

### 13.1 Historical Forecast Scenario

Configure the dashboard with:

- Institution: 2
- Forecast origin date: 2026-02-01
- Forecast origin hour: 11:00 UTC
- Provisioned capacity: 250 Mbps
- Planning safety margin: P90

Generate the forecast and inspect all five dashboard tabs.

![Historical forecast](../reports/evidence/kubernetes/screenshots/03-historical-forecast.png)

### 13.2 Historical Evaluation

Select the Historical comparison tab and click Compare with actual traffic.

![Historical evaluation](../reports/evidence/kubernetes/screenshots/07-historical-evaluation.png)

![Actual versus forecast](../reports/evidence/kubernetes/screenshots/08-actual-vs-forecast.png)

The application supports CSV and JSON downloads of hourly historical comparison results.

### 13.3 Future Forecast Scenario

Use the last available historical forecast origin:

- Institution: 2
- Forecast origin date: 2026-06-30
- Forecast origin hour: 21:00 UTC
- Provisioned capacity: 250 Mbps
- Planning safety margin: P90

Expected results:

| Metric | Expected result |
|---|---:|
| Peak point forecast | 216.13 Mbps |
| Peak planning demand | 326.05 Mbps |
| Peak planning utilization | 130.42% |
| Recommended capacity | 466 Mbps |
| Additional capacity | 216 Mbps |
| Critical hours | 24/24 |
| Observed actual hours | 0/24 |

![Future capacity risk](../reports/evidence/kubernetes/screenshots/11-future-capacity-risk.png)

Historical accuracy metrics correctly display N/A because subsequent actual observations are unavailable in the dataset.

![Unavailable future actuals](../reports/evidence/kubernetes/screenshots/12-future-unavailable-actuals.png)

## 14. Deployment Evidence

The deployment was verified on December 29, 2026.

![Kubernetes deployment status](../reports/evidence/kubernetes/screenshots/01-kubernetes-deployment.png)

![FastAPI Swagger UI](../reports/evidence/kubernetes/screenshots/02-api-swagger.png)

Recorded evidence:

- [Kubernetes node status](../reports/evidence/kubernetes/nodes.txt)
- [Deployment, pod, and service status](../reports/evidence/kubernetes/deployment-status.txt)
- [API health response](../reports/evidence/kubernetes/api-health.json)
- [Dashboard health response](../reports/evidence/kubernetes/dashboard-health.txt)
- [API equivalence results](../reports/evidence/kubernetes/api-equivalence-results.txt)
- [Complete screenshot collection](../reports/evidence/kubernetes/screenshots/)

## 15. Troubleshooting

### 15.1 Image Not Available

If a pod reports `ErrImageNeverPull`, verify that the required image has been built and loaded into the correct kind cluster.

```bash
docker exec corecapacity-control-plane crictl images
```

Repeat the relevant image loading command if necessary.

### 15.2 Pod Startup Failure

Inspect pod status and events:

```bash
kubectl --context kind-corecapacity \
  -n corecapacity-ai get pods
```

```bash
kubectl --context kind-corecapacity \
  -n corecapacity-ai get events \
  --sort-by=.metadata.creationTimestamp
```

Inspect application logs:

```bash
kubectl --context kind-corecapacity \
  -n corecapacity-ai \
  logs deployment/corecapacity-api --tail=100
```

```bash
kubectl --context kind-corecapacity \
  -n corecapacity-ai \
  logs deployment/corecapacity-dashboard --tail=100
```

Verify that the required runtime artifacts are present and accessible through the configured mounts.

### 15.3 Local Port Conflict

If ports 8000 or 8501 are already occupied, stop the conflicting CoreCapacity deployment or select alternative local port-forwarding ports.

For example:

```bash
kubectl --context kind-corecapacity \
  -n corecapacity-ai \
  port-forward --address 127.0.0.1 \
  service/corecapacity-dashboard 8502:8501
```

The dashboard would then be accessible at http://127.0.0.1:8502.

### 15.4 Known Intermittent Dashboard Runtime Issue

An intermittent ASGI exception was observed in both Docker Compose and Kubernetes:

```text
RuntimeError: Expected ASGI message
'http.response.start', but got
'http.response.body'.
```

The traceback involves Streamlit, Starlette static file serving, GZip middleware, and Uvicorn's httptools implementation.

The exact root cause has not been established.

Two occurrences were recorded during Kubernetes verification. No functional impact was observed during the tested forecasting, historical comparison, dashboard, or export workflows.

Both application pods remained healthy with zero restarts during the recorded verification period.

The verified dependency versions are retained for reproducibility. This issue remains an open runtime limitation and should be investigated before production deployment.

## 16. Safe Cleanup

Stop both port-forwarding sessions using Ctrl+C in their respective terminals.

To remove only the CoreCapacity application resources while retaining the cluster:

```bash
kubectl --context kind-corecapacity delete -k k8s
```

To remove the entire dedicated CoreCapacity kind cluster instead:

```bash
kind delete cluster --name corecapacity
```

Verify remaining clusters:

```bash
kind get clusters
```

Cluster deletion does not intentionally delete the original project files, downloaded runtime artifacts, or locally built Docker images.

Do not use global Docker pruning commands or delete unrelated Kubernetes clusters.

## 17. Limitations and Production Considerations

This deployment is intended for local development, educational evaluation, and reproducible demonstration.

Current limitations include:

- Single-node Kubernetes cluster.
- One replica per application deployment.
- HostPath volumes tied to the local kind node.
- No public ingress or external load balancer.
- No production authentication or TLS configuration.
- No horizontal autoscaling or high-availability configuration.
- Historical dataset rather than live network telemetry.
- Empirical planning margins that do not guarantee future coverage.
- Known intermittent dashboard ASGI exception.

A production deployment would require portable artifact storage, authenticated endpoints, TLS, monitoring, resource and load testing, security hardening, and operational validation.

## 18. Related Documentation

- [Project README](../README.md)
- [Runtime artifacts](../ARTIFACTS.md)
- [Dataset attribution and licensing](../DATA_LICENSE.md)
- [Reproducibility report](../reports/reproducibility.md)
- [Docker deployment verification](../reports/deployment_verification.md)

## Author

Rolando Bancod

CoreCapacity AI — Machine Learning Zoomcamp Capstone Project, 2026.

Project repository: https://github.com/robanc/corecapacity-ai

Project license: [MIT](../LICENSE), subject to the separate dataset attribution and licensing requirements.
