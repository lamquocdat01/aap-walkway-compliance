# AAP Walkway Compliance

Reference service for the **Walkway Compliance** business case of the Active AI Camera Platform (AAP).
Final project for **DDM501 – AI in Production: From Models to Systems**.

> A worker who leaves the allowed walking zone in a warehouse shares the floor with forklifts.
> The service flags every person whose **foot point** is outside the allowed zone, confirms it over
> several frames, and raises one alert per person. Business goal: **Zero LTI** (zero lost-time injuries).

## What this repository is (and is not)

- It **is** a self-contained, runnable implementation of the AAP `WalkwayChecker` decision logic,
  written from the AAP module specification, with a REST API, tests, CI, containers, monitoring
  and experiment tracking.
- It is **not** the AAP production source code, and it contains no factory footage, no camera
  credentials and no detector weights. The person and forklift detectors (YOLO + ByteTrack) run
  inside AAP; this service consumes their output (boxes and track IDs).
- Calibration and evaluation here use a **synthetic, labelled scenario set** (`data/scenarios/`),
  because real footage cannot be published. Figures quoted from AAP are marked as such.

## How it works

```mermaid
flowchart LR
    CAM[IP camera<br/>RTSP] --> DET[Detector + tracker<br/>person, vehicle, forklift]
    DET -->|boxes, track IDs| API[Walkway API<br/>FastAPI :8080]
    CFG[Polygon + thresholds<br/>per camera] --> API
    API --> CHK[WalkwayChecker<br/>foot point vs polygon]
    CHK --> CONF[Confirm 3 frames<br/>alert once per track]
    CONF -->|alert| OUT[Teams / dashboard]
    API -->|/metrics| PROM[Prometheus] --> GRAF[Grafana]
```

Per frame, for each person: skip low confidence, skip feet cut off at the frame bottom, skip people
inside a vehicle box, then compare the bottom-centre of the box with the allowed polygons. A person
is a candidate when the foot point is outside every polygon by more than `margin_ratio × box height`.
Forklift drivers are exempted with the forklift boxes, which are only requested when a candidate
exists. Every decision carries the foot point, the signed distance and the margin, so an alert can be
explained with one point and one polygon. Details: [ARCHITECTURE.md](ARCHITECTURE.md).

## Quick start

Requirements: Python 3.11+ (or Docker).

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements-dev.txt
export PYTHONPATH=src:.                                # Windows PowerShell: $env:PYTHONPATH="src;."

pytest -q                                              # 45 tests
uvicorn walkway.api:app --port 8080                    # API + Swagger UI at http://localhost:8080/docs
python scripts/demo_requests.py                        # in a second terminal: a person walks out of the zone
```

Expected demo output: the person becomes a `violation` on frame 5 and the single alert is raised on
frame 7 (third violating frame).

### Full stack with Docker Compose

```bash
cp .env.example .env          # set GRAFANA_ADMIN_PASSWORD
docker compose up -d --build
```

| Service | URL | Purpose |
|---|---|---|
| Walkway API | http://localhost:8080/docs | REST API and Swagger UI |
| Prometheus | http://localhost:9090 | Metrics and alert rules |
| Grafana | http://localhost:3000 | "Walkway Compliance" dashboard (provisioned) |
| MLflow | http://localhost:5001 | Experiment tracking |

## Usage

```bash
# 1. Draw the allowed zone for a camera (normalized coordinates)
curl -X PUT localhost:8080/v1/cameras/outbound-1/config -H 'Content-Type: application/json' \
  -d '{"polygons": [[[0.30,0.95],[0.42,0.20],[0.58,0.20],[0.70,0.95]]]}'

# 2. Send detector output frame by frame
curl -X POST localhost:8080/v1/cameras/outbound-1/frames -H 'Content-Type: application/json' \
  -d '{"frame_width":1920,"frame_height":1080,
       "detections":[{"track_id":1,"cls":"person","confidence":0.9,"bbox":[1500,520,1590,800]}]}'
```

API reference: [docs/API.md](docs/API.md) · OpenAPI document: [docs/openapi.json](docs/openapi.json).

## ML pipeline

```bash
python scripts/make_scenarios.py                 # data ingestion: 720 train / 480 test scenarios
export MLFLOW_TRACKING_URI=sqlite:///mlflow.db   # or http://localhost:5001 with the Compose stack
python -m pipeline.calibrate                     # grid search of margin_ratio x min_confidence, logged to MLflow
python -m pipeline.evaluate                      # held-out metrics + per-distance slice -> reports/evaluation.json
```

The decision is a geometric rule, so "training" means calibrating its operating point. The rule
selected is: highest recall among settings with precision ≥ 0.99 on the train split.

Result on the held-out synthetic test split (480 scenarios, `margin_ratio=0.02`, `min_confidence=0.25`):

| Slice | Precision | Recall | F1 | False-positive rate | Support |
|---|---|---|---|---|---|
| Overall | 0.986 | 0.990 | 0.988 | 0.021 | 480 |
| Near | 0.988 | 0.965 | 0.977 | 0.011 | 178 |
| Mid | 0.980 | 1.000 | 0.990 | 0.041 | 219 |
| Far | 1.000 | 1.000 | 1.000 | 0.000 | 83 |

These numbers describe the rule under simulated detector noise. They are **not** field accuracy.
The AAP deployment keeps `margin_ratio=0.10` (the service default) until labelled site video is available.

Figures reported by the AAP project (not reproducible from this repository): forklift detector v2
mAP50 0.928 and recall 0.928 on 70 validation images from one warehouse camera (0.452 when trained
on public data only); person detector AP@50 79.96% on COCO val2017.

## Second business case: PPE (helmet) detection

The factory also asks for alerts when a worker does not wear a safety helmet. The data pipeline,
the Kaggle training notebooks and the history of the PPE model (`PPE_01` to `PPE_04`) are in
[`ppe/`](ppe/README.md). In short:

- `ppe/benchmark/` is a snapshot of the research repository
  [`ppe-unified-benchmark`](https://github.com/lamquocdat01/ppe-unified-benchmark): two-tier leakage
  audit, the PPE-Unified dataset build, an eight-point validator and the Kaggle notebooks.
- `PPE_04` (YOLO26s trained on PPE-Unified v1) reaches mAP@50 0.897 on the 8 classes it shares with
  the earlier `PPE_01`, which reaches 0.796 on the same 1,795 test images. Helmet AP@50 goes from
  0.728 to 0.950 and no_helmet from 0.742 to 0.930.
- These figures come from the AAP project's evaluation report, copied to `ppe/results/`. They are
  optimistic: on the stricter v1.1 split the same architecture reaches 0.580. See `ppe/README.md`.

## Repository layout

```
src/walkway/        geometry, checker, confirmation, schemas, metrics, FastAPI app
pipeline/           data loading + validation, calibration, evaluation (MLflow)
scripts/            scenario generator, OpenAPI export, demo client
data/scenarios/     synthetic labelled scenarios (train/test JSONL)
models/             calibrated parameters
reports/            latest evaluation report
tests/              unit, integration, data_quality, model_validation
monitoring/         Prometheus config + alert rules, Grafana provisioning + dashboard
.github/workflows/  CI: lint, four test suites, OpenAPI check, Docker build + smoke test
docs/               API reference, OpenAPI, user guide, responsible AI
ppe/                PPE (helmet) pipeline: leakage audit, validator, Kaggle notebooks, model versions
```

## Rubric map (DDM501)

| Component | Where |
|---|---|
| A. Problem & requirements | This README, [ARCHITECTURE.md](ARCHITECTURE.md) §1 |
| B. Design & architecture | [ARCHITECTURE.md](ARCHITECTURE.md) |
| C. ML pipeline | `scripts/make_scenarios.py`, `pipeline/`, MLflow; PPE pipeline and Kaggle notebooks in [`ppe/`](ppe/README.md) |
| C. Deployment | `src/walkway/api.py`, `Dockerfile`, `docker-compose.yml` |
| C. Monitoring | `src/walkway/metrics.py`, `monitoring/` |
| D. Testing & CI/CD | `tests/`, `.github/workflows/ci.yml` |
| E. Responsible AI | [docs/RESPONSIBLE_AI.md](docs/RESPONSIBLE_AI.md) |
| F. Documentation | README, [docs/API.md](docs/API.md), [docs/USER_GUIDE.md](docs/USER_GUIDE.md) |

## Known limitations

- Synthetic evaluation only; no end-to-end run on a live RTSP camera in this repository.
- The Docker Compose stack was written and syntax-checked but was not started in the environment
  where this repository was prepared. CI builds and smoke-tests the API image.
- Cleaning staff with warning lights are not exempted yet (open requirement from the factory).
- A person whose legs are hidden gets a foot point that is too high and can be misjudged.
- Alerts are de-duplicated per track ID; a person who leaves the frame and returns is alerted again.
- Camera state is kept in memory: configurations are lost when the API restarts.

## Team

See [CONTRIBUTING.md](CONTRIBUTING.md).

## Acknowledgements

The AAP forklift detector was trained with the public `keremberke/forklift-object-detection`
dataset (CC BY 4.0) in addition to self-labelled images. No dataset files are redistributed here.
The PPE work builds on three public Roboflow Universe datasets (CC BY 4.0) and SH17; see
`ppe/benchmark/README.md` for attribution. `ppe/benchmark/` is MIT-licensed code by Lam Quoc Dat.
