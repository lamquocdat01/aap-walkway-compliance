# API reference

Base URL: `http://localhost:8080`. Interactive documentation (Swagger UI): `/docs`. ReDoc: `/redoc`.
Machine-readable document: [`openapi.json`](openapi.json) (also served at `/openapi.json`).

| Method | Path | Purpose |
|---|---|---|
| GET | `/health` | Liveness, version, number of configured cameras |
| GET | `/metrics` | Prometheus metrics |
| POST | `/v1/check` | Stateless check of one frame with an inline configuration |
| PUT | `/v1/cameras/{camera_id}/config` | Create or replace a camera configuration (resets its session) |
| GET | `/v1/cameras/{camera_id}/config` | Read a camera configuration |
| POST | `/v1/cameras/{camera_id}/frames` | Check one frame of a stream; returns decisions and new alerts |
| POST | `/v1/cameras/{camera_id}/reset` | Forget confirmation counters and sent alerts |
| DELETE | `/v1/cameras/{camera_id}` | Remove a camera |

## Configuration (`WalkwayConfig`)

| Field | Default | Limits | Meaning |
|---|---|---|---|
| `polygons` | `[]` | ≤ 10 polygons, 3–100 points each, 0–1 when normalized | Allowed walking zones |
| `coord_mode` | `normalized` | `normalized`, `pixel`, `auto` | How polygon coordinates are read |
| `target_classes` | `["person"]` | | Classes that are checked |
| `min_confidence` | `0.35` | 0.1–1.0 | Minimum detector confidence |
| `margin_ratio` | `0.10` | 0–0.5 | Tolerance near the line = ratio × box height |
| `ignore_border_px` | `3` | ≥ 0 | Skip boxes touching the frame bottom |
| `exempt_classes` | `["truck","bus","car"]` | | Vehicle classes used as driver proxy |
| `exempt_overlap` | `0.6` | 0–1 | Share of the person box inside a vehicle/forklift box to exempt |
| `confirm_frames` | `3` | ≥ 1 | Violating frames per track before an alert |

## Frame request

```json
{
  "frame_width": 1920,
  "frame_height": 1080,
  "detections": [
    {"track_id": 1, "cls": "person", "confidence": 0.9, "bbox": [1500, 520, 1590, 800]}
  ],
  "forklifts": [
    {"track_id": 60, "cls": "forklift", "confidence": 0.8, "bbox": [1400, 400, 1700, 850]}
  ]
}
```

`forklifts` is optional: send it only when the forklift model was run. `bbox` is `[x1, y1, x2, y2]` in pixels.

## Frame response

```json
{
  "decisions": [
    {
      "track_id": 1,
      "reason": "violation",
      "violation": true,
      "foot_point": [1545.0, 800.0],
      "signed_distance_px": -255.16,
      "margin_px": 28.0,
      "nearest_polygon": 0,
      "explanation": "foot point is 255.2px outside zone 0 (margin 28.0px)"
    }
  ],
  "violations": [1],
  "polygons_configured": true,
  "alerts": []
}
```

`reason` is one of `compliant`, `violation`, `low_confidence`, `foot_cut_off`, `exempt_vehicle`,
`exempt_forklift`. An entry appears in `alerts` once per track, on the frame where the track reaches
`confirm_frames` violating frames:

```json
{
  "camera_id": "outbound-1",
  "track_id": 1,
  "event_type": "walkway_violation",
  "message": "Nhân viên đi ra khỏi khu vực đường đi cho phép",
  "frames_confirmed": 3,
  "foot_point": [1545.0, 800.0],
  "signed_distance_px": -255.16
}
```

## Errors

| Status | When |
|---|---|
| 404 | The camera has no configuration |
| 422 | Validation failed (polygon limits, degenerate box, thresholds out of range) |

## Metrics

| Metric | Type | Labels |
|---|---|---|
| `walkway_frames_total` | counter | `camera_id` |
| `walkway_decisions_total` | counter | `camera_id`, `reason` |
| `walkway_alerts_total` | counter | `camera_id` |
| `walkway_frames_without_polygons_total` | counter | `camera_id` |
| `walkway_check_duration_seconds` | histogram | |
| `walkway_cameras_configured` | gauge | |
