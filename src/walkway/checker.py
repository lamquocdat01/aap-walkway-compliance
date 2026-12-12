"""WalkwayChecker: decides, per frame, who is outside the allowed walking zone.

The algorithm follows the AAP WalkwayChecker specification (steps 0-8):

0. no detections                       -> nothing to do
1. no polygons configured              -> nothing can be "outside"
2. convert polygons to frame pixels
3. keep target classes with enough confidence; collect exempt vehicle boxes
4. drop persons whose feet are cut off by the frame bottom
5. drop persons mostly inside a COCO vehicle box (driver proxy)
6. foot-point outside every polygon by more than margin -> candidate
7. only if there are candidates: ask the forklift model; candidates mostly
   inside a forklift box are exempt (forklift driver). If the forklift model
   fails, candidates stay violations (fail-safe).
8. remaining candidates are violations

The checker is stateless. Confirmation over several frames and alert
de-duplication live in :mod:`walkway.confirm`.
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Sequence

from . import geometry as geo
from .schemas import Decision, Detection, Reason, WalkwayConfig

logger = logging.getLogger(__name__)

ForkliftProvider = Callable[[], Sequence[Detection]]


class WalkwayChecker:
    def __init__(self, config: WalkwayConfig):
        self.config = config
        self._pixel_cache: dict[tuple[int, int], list] = {}
        self._warned_empty = False

    def _polygons(self, frame_w: int, frame_h: int):
        key = (frame_w, frame_h)
        if key not in self._pixel_cache:
            self._pixel_cache[key] = geo.to_pixel_polygons(
                self.config.polygons, frame_w, frame_h, self.config.coord_mode
            )
        return self._pixel_cache[key]

    def process(
        self,
        detections: Sequence[Detection],
        frame_w: int,
        frame_h: int,
        forklift_provider: ForkliftProvider | None = None,
    ) -> list[Decision]:
        """Return one explainable decision per target-class detection."""
        cfg = self.config
        if not detections:
            return []
        if not cfg.polygons:
            if not self._warned_empty:
                logger.warning("walkway polygons are not configured; no violation can be raised")
                self._warned_empty = True
            return []

        polygons = self._polygons(frame_w, frame_h)
        persons = [d for d in detections if d.cls in cfg.target_classes]
        vehicles = [d.bbox for d in detections if d.cls in cfg.exempt_classes]

        decisions: list[Decision] = []
        candidates: list[tuple[Detection, Decision]] = []

        for det in persons:
            if det.confidence < cfg.min_confidence:
                decisions.append(
                    Decision(
                        track_id=det.track_id,
                        reason=Reason.LOW_CONFIDENCE,
                        violation=False,
                        explanation=f"confidence {det.confidence:.2f} < {cfg.min_confidence:.2f}",
                    )
                )
                continue
            if det.bbox[3] >= frame_h - cfg.ignore_border_px:
                decisions.append(
                    Decision(
                        track_id=det.track_id,
                        reason=Reason.FOOT_CUT_OFF,
                        violation=False,
                        explanation="bbox touches the frame bottom; foot position is unreliable",
                    )
                )
                continue
            if any(geo.overlap_ratio(det.bbox, v) >= cfg.exempt_overlap for v in vehicles):
                decisions.append(
                    Decision(
                        track_id=det.track_id,
                        reason=Reason.EXEMPT_VEHICLE,
                        violation=False,
                        explanation="person box is mostly inside a vehicle box (driver proxy)",
                    )
                )
                continue

            foot = geo.foot_point(det.bbox)
            dist, idx = geo.best_signed_distance(foot, polygons)
            margin = cfg.margin_ratio * (det.bbox[3] - det.bbox[1])
            outside = dist < -margin
            decision = Decision(
                track_id=det.track_id,
                reason=Reason.VIOLATION if outside else Reason.COMPLIANT,
                violation=outside,
                foot_point=foot,
                signed_distance_px=round(dist, 2),
                margin_px=round(margin, 2),
                nearest_polygon=idx,
                explanation=(
                    f"foot point is {abs(dist):.1f}px outside zone {idx} (margin {margin:.1f}px)"
                    if outside
                    else f"foot point is inside zone {idx} or within the {margin:.1f}px margin"
                ),
            )
            decisions.append(decision)
            if outside:
                candidates.append((det, decision))

        if candidates and forklift_provider is not None:
            try:
                forklifts = [f.bbox for f in forklift_provider()]
            except Exception:  # fail-safe: keep the violations
                logger.exception("forklift model failed; keeping walkway candidates as violations")
                forklifts = []
            for det, decision in candidates:
                if any(geo.overlap_ratio(det.bbox, f) >= cfg.exempt_overlap for f in forklifts):
                    decision.reason = Reason.EXEMPT_FORKLIFT
                    decision.violation = False
                    decision.explanation = "person box is mostly inside a forklift box (driver)"
        return decisions
