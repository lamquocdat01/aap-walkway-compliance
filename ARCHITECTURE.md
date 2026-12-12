# Architecture

## 1. Problem and requirements

**Business context.** The company runs five factories with more than 2,000 workers, around the
clock. Safety supervision is manual and cannot cover every area and shift. In the outbound
warehouse, pedestrians and forklifts share the floor; walking outside the painted walkway is one of
six behaviours the factory asked the AI camera system to detect.

**Requirement (factory wording).** "An employee leaves the permitted walking area", except cleaning
staff with a cart or warning light. Forklift drivers on their vehicle are not pedestrians.

**Users.** EHS officers receive alerts with evidence; warehouse managers review statistics; system
administrators draw the allowed zone per camera.

**Success metrics.**

| Level | Metric | Target |
|---|---|---|
| Business | Lost-time injuries (LTI) | Zero LTI |
| Business | Walkway violations that reach EHS with evidence | Every confirmed violation |
| System | Frames before an alert | 3 violating frames per track |
| System | Alerts per person | 1 per track per session |
| System | Check latency (p95) | < 50 ms (alert rule) |
| Model | Precision of the rule on the held-out set | ≥ 0.95 (AAP readiness criterion) |
| Model | Recall gap between near and far persons | ≤ 0.10 |

**Scope.** One decision service for the walkway rule. Out of scope: video decoding, object
detection and tracking, notification delivery (all provided by AAP).

**Constraints.** Processing stays on the edge box in the factory; video does not leave the site.

## 2. System context

```mermaid
flowchart TB
    subgraph AAP["AAP edge box (existing platform)"]
        RTSP[RTSP handler] --> YOLO[YOLO26s person model 960<br/>+ ByteTrack]
        YOLO --> PIPE[AI pipeline]
        FORK[Forklift model<br/>on demand] --> PIPE
        WEB[Web: draw polygon,<br/>thresholds] --> DB[(PostgreSQL)]
        DB --> PIPE
        PIPE --> ALERT[Alert builder] --> TEAMS[Teams / dashboard]
    end
    subgraph REPO["This repository"]
        API[Walkway API] --> CHECKER[WalkwayChecker]
        CHECKER --> CONFIRM[ViolationConfirmer]
        API --> METRICS[/metrics/]
    end
    PIPE -. boxes + track IDs .-> API
    API -. decisions + alerts .-> PIPE
    METRICS --> PROM[Prometheus] --> GRAF[Grafana]
    PROM --> RULES[Alert rules]
```

In AAP the checker runs in-process inside the AI engine. This repository exposes the same logic as
a separate HTTP service so it can be tested, deployed and monitored on its own.

## 3. Components

| Component | File | Responsibility |
|---|---|---|
| Geometry | `src/walkway/geometry.py` | Point-in-polygon, signed distance, box overlap, polygon scaling |
| Schemas | `src/walkway/schemas.py` | Config limits, request/response validation |
| WalkwayChecker | `src/walkway/checker.py` | Stateless per-frame decision (steps 0–8) |
| ViolationConfirmer | `src/walkway/confirm.py` | Cumulative frame count per track, one alert per track |
| API | `src/walkway/api.py` | REST endpoints, per-camera state, OpenAPI |
| Metrics | `src/walkway/metrics.py` | Prometheus counters, histogram, gauge |
| Pipeline | `pipeline/` | Data validation, calibration, evaluation, MLflow logging |

## 4. Data flow per frame

```mermaid
flowchart LR
    A[Detections] --> B{Polygons<br/>configured?}
    B -- no --> Z[No decision]
    B -- yes --> C[Filter class<br/>and confidence]
    C --> D[Drop feet cut off<br/>at frame bottom]
    D --> E[Drop persons inside<br/>vehicle boxes]
    E --> F[Foot point vs polygons<br/>signed distance, margin]
    F -- inside or within margin --> OK[Compliant]
    F -- outside --> G{Forklift boxes:<br/>driver?}
    G -- yes --> EX[Exempt]
    G -- no / model failed --> V[Violation]
    V --> H[Count per track >= 3] --> I[Alert once]
```

Key design choices:

- **Foot point, not box centre.** With an oblique camera the body overlaps other floor areas; the
  feet show where the person stands.
- **Margin proportional to box height.** A fixed pixel tolerance would be too strict for near
  persons and too loose for far ones.
- **Inside any polygon is compliant.** Several allowed zones can be drawn per camera (max 10).
- **Lazy forklift check.** The forklift model is only consulted when a candidate exists, saving
  compute on normal frames.
- **Fail-safe.** If the forklift model fails, candidates remain violations.
- **Cumulative confirmation.** The per-track count is not reset by compliant frames in between.

## 5. Technology choices and trade-offs

| Decision | Choice | Why | Trade-off |
|---|---|---|---|
| Where it runs | Edge, Docker | Video stays on site, low latency | Harder to scale horizontally |
| Decision logic | Geometric rule | Explainable, no training data needed, testable | Depends on detector box quality |
| Geometry library | NumPy only | Small image, no OpenCV system packages | Re-implements `pointPolygonTest` (unit-tested) |
| API | FastAPI + Pydantic | Validation and OpenAPI for free | Detector must call over HTTP (or import the package) |
| State | In-memory per camera | Simple, fast | Lost on restart; single replica only |
| Monitoring | Prometheus + Grafana | Standard, pull-based, alert rules as code | Two more containers on the edge box |
| Experiment tracking | MLflow (SQLite backend) | Runs, parameters and reports in one place | Another service to operate |

**Scalability.** One replica handles many cameras because a check costs about 1 ms of CPU for a
frame with 20 persons (measured on a development machine); the detector is the bottleneck. Scaling out needs the camera state moved to Redis or
PostgreSQL. **Cost.** No GPU and no licence for this service. **Complexity.** Three extra
containers (Prometheus, Grafana, MLflow) in exchange for observability and reproducibility.

## 6. Deployment view

`docker-compose.yml` starts four services on one network: `walkway-api` (8080), `prometheus`
(9090, scrapes `walkway-api:8080/metrics` every 15 s and loads `alert_rules.yml`), `grafana` (3000,
datasource and dashboard provisioned from files) and `mlflow` (5001 on the host). Named volumes keep
Prometheus, Grafana and MLflow data.

## 7. Security notes

The API has no authentication because it is meant to sit on the internal Docker network behind the
AAP backend (JWT, RBAC, HTTPS). Do not publish port 8080 outside the edge box. Grafana credentials
come from `.env`, which is git-ignored. The container runs as a non-root user.
