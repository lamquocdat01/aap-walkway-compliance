"""Prometheus metrics exposed at /metrics."""

from prometheus_client import Counter, Gauge, Histogram

FRAMES = Counter("walkway_frames_total", "Frames checked", ["camera_id"])
DECISIONS = Counter("walkway_decisions_total", "Per-person decisions", ["camera_id", "reason"])
ALERTS = Counter("walkway_alerts_total", "Confirmed walkway violations", ["camera_id"])
CHECK_SECONDS = Histogram(
    "walkway_check_duration_seconds",
    "Time spent in WalkwayChecker.process",
    buckets=(0.0005, 0.001, 0.0025, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25),
)
CAMERAS = Gauge("walkway_cameras_configured", "Cameras with a walkway configuration")
UNCONFIGURED = Counter(
    "walkway_frames_without_polygons_total", "Frames received for a camera with no polygons", ["camera_id"]
)
