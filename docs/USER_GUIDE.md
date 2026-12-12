# User guide: deployment and operation

## 1. Deploy

```bash
git clone https://github.com/lamquocdat01/aap-walkway-compliance.git
cd aap-walkway-compliance
cp .env.example .env            # set GRAFANA_ADMIN_PASSWORD
docker compose up -d --build
docker compose ps               # walkway-api should become healthy
curl http://localhost:8080/health
```

Update: `git pull && docker compose up -d --build`. Stop: `docker compose down` (add `-v` to also
delete Prometheus, Grafana and MLflow data).

## 2. Configure a camera

1. Take a snapshot of the camera and mark the floor of the walkway. The polygon must follow the
   **floor**, because the check uses the feet, not the body.
2. Express the points as fractions of the frame width and height (0–1).
3. Send the configuration:
   ```bash
   curl -X PUT localhost:8080/v1/cameras/outbound-1/config -H 'Content-Type: application/json' \
     -d '{"polygons": [[[0.30,0.95],[0.42,0.20],[0.58,0.20],[0.70,0.95]]], "margin_ratio": 0.10}'
   ```
4. Replacing a configuration resets the camera's confirmation counters.

Configurations are kept in memory. After an API restart, send them again (in AAP the backend does
this from its database when a stream starts).

## 3. Send frames

The detector posts each inferred frame to `/v1/cameras/{camera_id}/frames`. Read `alerts` in the
response and forward them to the notification channel. To try it without a detector:

```bash
python scripts/demo_requests.py --url http://localhost:8080
```

## 4. Monitor

- Grafana → folder **Walkway** → dashboard **Walkway Compliance**: violations in 24 h, frames per
  second, decisions by reason, check latency.
- Prometheus → **Alerts**: `WalkwayApiDown`, `WalkwayNoFrames`, `WalkwayCameraWithoutPolygons`,
  `WalkwaySlowChecks`, `WalkwayAlertBurst` (defined in `monitoring/alert_rules.yml`).

Prometheus evaluates the rules; no Alertmanager is included, so rule states are visible in the
Prometheus UI and in Grafana only.

## 5. Tune

| Symptom | Likely cause | Action |
|---|---|---|
| No alert ever | No polygon, or frames sent to another camera ID | Check `polygons_configured` in the response and the `WalkwayCameraWithoutPolygons` alert |
| Flickering alerts for people on the line | `margin_ratio` too small | Increase it (max 0.5) |
| People at the bottom edge are never flagged | Feet cut off by the frame | By design; widen the camera view |
| Forklift drivers are flagged | Forklift boxes missing or too small | Check the forklift model; send `forklifts` |
| The same person is alerted repeatedly | Tracker ID changed | Limitation of per-track de-duplication |
| Many `low_confidence` decisions | Small or dark persons | Lower `min_confidence` (min 0.1) or improve the detector |

## 6. Re-run the ML pipeline

```bash
export PYTHONPATH=src:. MLFLOW_TRACKING_URI=http://localhost:5001
python scripts/make_scenarios.py
python -m pipeline.calibrate
python -m pipeline.evaluate
```

Open MLflow at http://localhost:5001 to compare the grid-search runs and the test report.
