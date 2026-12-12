"""Pydantic models: configuration, request and response payloads."""

from __future__ import annotations

from enum import StrEnum
from typing import Literal

from pydantic import BaseModel, Field, field_validator, model_validator

MAX_POLYGONS = 10
MIN_POINTS = 3
MAX_POINTS = 100


class WalkwayConfig(BaseModel):
    """Per-camera walkway configuration.

    Defaults and validation limits follow the AAP WalkwayChecker specification.
    """

    polygons: list[list[tuple[float, float]]] = Field(
        default_factory=list,
        description="Allowed walking zones. Each polygon is a list of [x, y] points, "
        "normalized to 0..1 of the frame size.",
    )
    coord_mode: Literal["auto", "normalized", "pixel"] = "normalized"
    target_classes: list[str] = Field(default_factory=lambda: ["person"])
    min_confidence: float = Field(0.35, ge=0.1, le=1.0)
    margin_ratio: float = Field(
        0.10, ge=0.0, le=0.5, description="Tolerance near the line = ratio x bbox height."
    )
    ignore_border_px: int = Field(3, ge=0, description="Skip persons whose bbox touches the frame bottom.")
    exempt_classes: list[str] = Field(default_factory=lambda: ["truck", "bus", "car"])
    exempt_overlap: float = Field(0.6, gt=0.0, le=1.0)
    confirm_frames: int = Field(3, ge=1, description="Violating frames per track before alerting.")

    @field_validator("polygons")
    @classmethod
    def _check_polygons(cls, polygons: list[list[tuple[float, float]]]):
        if len(polygons) > MAX_POLYGONS:
            raise ValueError(f"at most {MAX_POLYGONS} polygons are allowed")
        for idx, poly in enumerate(polygons):
            if not MIN_POINTS <= len(poly) <= MAX_POINTS:
                raise ValueError(f"polygon {idx} must have {MIN_POINTS}..{MAX_POINTS} points")
        return polygons

    @model_validator(mode="after")
    def _check_range(self):
        if self.coord_mode == "normalized":
            for idx, poly in enumerate(self.polygons):
                for x, y in poly:
                    if not (0.0 <= x <= 1.0 and 0.0 <= y <= 1.0):
                        raise ValueError(f"polygon {idx}: normalized coordinates must be within 0..1")
        return self


class Detection(BaseModel):
    """One detected object in a frame (output of the detector + tracker)."""

    track_id: int = Field(..., description="Tracker ID, stable across frames.")
    cls: str = Field("person", description="Class name, e.g. person, truck, forklift.")
    confidence: float = Field(..., ge=0.0, le=1.0)
    bbox: tuple[float, float, float, float] = Field(..., description="x1, y1, x2, y2 in pixels.")

    @field_validator("bbox")
    @classmethod
    def _check_bbox(cls, bbox):
        x1, y1, x2, y2 = bbox
        if x2 <= x1 or y2 <= y1:
            raise ValueError("bbox must satisfy x2 > x1 and y2 > y1")
        return bbox


class Reason(StrEnum):
    COMPLIANT = "compliant"
    VIOLATION = "violation"
    LOW_CONFIDENCE = "low_confidence"
    FOOT_CUT_OFF = "foot_cut_off"
    EXEMPT_VEHICLE = "exempt_vehicle"
    EXEMPT_FORKLIFT = "exempt_forklift"


class Decision(BaseModel):
    """Explainable per-person decision: one point against one polygon."""

    track_id: int
    reason: Reason
    violation: bool
    foot_point: tuple[float, float] | None = None
    signed_distance_px: float | None = Field(
        None, description="> 0 inside the nearest allowed zone, < 0 outside."
    )
    margin_px: float | None = None
    nearest_polygon: int | None = None
    explanation: str


class FrameRequest(BaseModel):
    frame_width: int = Field(..., gt=0)
    frame_height: int = Field(..., gt=0)
    detections: list[Detection] = Field(default_factory=list)
    forklifts: list[Detection] | None = Field(
        None,
        description="Forklift boxes from the dedicated forklift model. Only needed when "
        "there is a violation candidate; omit when the model was not run.",
    )


class CheckRequest(FrameRequest):
    config: WalkwayConfig


class CheckResponse(BaseModel):
    decisions: list[Decision]
    violations: list[int] = Field(..., description="Track IDs violating in this frame.")
    polygons_configured: bool


class Alert(BaseModel):
    camera_id: str
    track_id: int
    event_type: Literal["walkway_violation"] = "walkway_violation"
    message: str
    frames_confirmed: int
    foot_point: tuple[float, float] | None
    signed_distance_px: float | None


class FrameResponse(CheckResponse):
    alerts: list[Alert] = Field(..., description="Newly confirmed violations (once per track).")


class HealthResponse(BaseModel):
    status: Literal["ok"] = "ok"
    version: str
    cameras: int
