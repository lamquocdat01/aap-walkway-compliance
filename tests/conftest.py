import pytest

from walkway.schemas import Detection, WalkwayConfig

FRAME_W, FRAME_H = 1000, 1000
# allowed zone: the vertical band x in [400, 600]
BAND = [[0.4, 0.0], [0.6, 0.0], [0.6, 1.0], [0.4, 1.0]]


@pytest.fixture
def config() -> WalkwayConfig:
    return WalkwayConfig(polygons=[BAND])


def person(track_id: int, cx: float, y2: float = 500.0, h: float = 200.0, w: float = 60.0, conf: float = 0.9):
    return Detection(track_id=track_id, cls="person", confidence=conf, bbox=(cx - w / 2, y2 - h, cx + w / 2, y2))


def box(track_id: int, cls: str, x1: float, y1: float, x2: float, y2: float, conf: float = 0.9):
    return Detection(track_id=track_id, cls=cls, confidence=conf, bbox=(x1, y1, x2, y2))
