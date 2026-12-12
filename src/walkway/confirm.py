"""Frame confirmation and alert de-duplication (pipeline side of the spec).

A track is alerted once per session, after it has been seen violating in
``confirm_frames`` frames. The count is cumulative per track and is not reset
by compliant frames in between, matching the AAP live path.
"""

from __future__ import annotations

from collections import defaultdict

from .schemas import Alert, Decision

ALERT_MESSAGE = "Nhân viên đi ra khỏi khu vực đường đi cho phép"


class ViolationConfirmer:
    def __init__(self, camera_id: str, confirm_frames: int = 3):
        self.camera_id = camera_id
        self.confirm_frames = confirm_frames
        self._counts: dict[int, int] = defaultdict(int)
        self._alerted: set[int] = set()

    def update(self, decisions: list[Decision]) -> list[Alert]:
        alerts: list[Alert] = []
        for d in decisions:
            if not d.violation:
                continue
            self._counts[d.track_id] += 1
            if self._counts[d.track_id] >= self.confirm_frames and d.track_id not in self._alerted:
                self._alerted.add(d.track_id)
                alerts.append(
                    Alert(
                        camera_id=self.camera_id,
                        track_id=d.track_id,
                        message=ALERT_MESSAGE,
                        frames_confirmed=self._counts[d.track_id],
                        foot_point=d.foot_point,
                        signed_distance_px=d.signed_distance_px,
                    )
                )
        return alerts

    def reset(self) -> None:
        self._counts.clear()
        self._alerted.clear()
