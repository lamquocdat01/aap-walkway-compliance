"""REST API for the Walkway Compliance service (FastAPI, OpenAPI at /docs)."""

from __future__ import annotations

import time

from fastapi import FastAPI, HTTPException, Response
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest

from . import __version__, metrics
from .checker import WalkwayChecker
from .confirm import ViolationConfirmer
from .schemas import (
    CheckRequest,
    CheckResponse,
    FrameRequest,
    FrameResponse,
    HealthResponse,
    WalkwayConfig,
)

STATELESS = "_stateless"


class CameraState:
    def __init__(self, camera_id: str, config: WalkwayConfig):
        self.config = config
        self.checker = WalkwayChecker(config)
        self.confirmer = ViolationConfirmer(camera_id, config.confirm_frames)


def _run(checker: WalkwayChecker, req: FrameRequest, camera_id: str):
    provider = (lambda: req.forklifts) if req.forklifts is not None else None
    start = time.perf_counter()
    decisions = checker.process(req.detections, req.frame_width, req.frame_height, provider)
    metrics.CHECK_SECONDS.observe(time.perf_counter() - start)
    metrics.FRAMES.labels(camera_id).inc()
    for d in decisions:
        metrics.DECISIONS.labels(camera_id, d.reason.value).inc()
    return decisions


def create_app() -> FastAPI:
    app = FastAPI(
        title="Walkway Compliance API",
        version=__version__,
        description=(
            "Reference service for the AAP Walkway Compliance business case: detects people "
            "whose foot point is outside the allowed walking zone. The service receives "
            "detector output (boxes and track IDs) and returns explainable decisions."
        ),
    )
    cameras: dict[str, CameraState] = {}
    app.state.cameras = cameras

    @app.get("/health", response_model=HealthResponse, tags=["operations"])
    def health():
        return HealthResponse(version=__version__, cameras=len(cameras))

    @app.get("/metrics", tags=["operations"], response_class=Response)
    def prometheus_metrics():
        return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)

    @app.post("/v1/check", response_model=CheckResponse, tags=["inference"])
    def check(req: CheckRequest):
        """Stateless check of a single frame with an inline configuration."""
        decisions = _run(WalkwayChecker(req.config), req, STATELESS)
        return CheckResponse(
            decisions=decisions,
            violations=[d.track_id for d in decisions if d.violation],
            polygons_configured=bool(req.config.polygons),
        )

    @app.put("/v1/cameras/{camera_id}/config", response_model=WalkwayConfig, tags=["configuration"])
    def put_config(camera_id: str, config: WalkwayConfig):
        """Create or replace a camera's walkway configuration (resets its session)."""
        cameras[camera_id] = CameraState(camera_id, config)
        metrics.CAMERAS.set(len(cameras))
        return config

    @app.get("/v1/cameras/{camera_id}/config", response_model=WalkwayConfig, tags=["configuration"])
    def get_config(camera_id: str):
        if camera_id not in cameras:
            raise HTTPException(404, "camera has no walkway configuration")
        return cameras[camera_id].config

    @app.delete("/v1/cameras/{camera_id}", status_code=204, tags=["configuration"])
    def delete_camera(camera_id: str):
        if cameras.pop(camera_id, None) is None:
            raise HTTPException(404, "camera has no walkway configuration")
        metrics.CAMERAS.set(len(cameras))
        return Response(status_code=204)

    @app.post("/v1/cameras/{camera_id}/frames", response_model=FrameResponse, tags=["inference"])
    def post_frame(camera_id: str, req: FrameRequest):
        """Check one frame of a camera stream.

        Violations are confirmed over `confirm_frames` frames per track and each
        track is alerted once per session.
        """
        state = cameras.get(camera_id)
        if state is None:
            raise HTTPException(404, "camera has no walkway configuration")
        if not state.config.polygons:
            metrics.UNCONFIGURED.labels(camera_id).inc()
        decisions = _run(state.checker, req, camera_id)
        alerts = state.confirmer.update(decisions)
        for _ in alerts:
            metrics.ALERTS.labels(camera_id).inc()
        return FrameResponse(
            decisions=decisions,
            violations=[d.track_id for d in decisions if d.violation],
            polygons_configured=bool(state.config.polygons),
            alerts=alerts,
        )

    @app.post("/v1/cameras/{camera_id}/reset", status_code=204, tags=["configuration"])
    def reset_session(camera_id: str):
        """Forget confirmation counters and sent alerts for a camera."""
        if camera_id not in cameras:
            raise HTTPException(404, "camera has no walkway configuration")
        cameras[camera_id].confirmer.reset()
        return Response(status_code=204)

    return app


app = create_app()
