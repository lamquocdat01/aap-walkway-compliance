import pytest
from fastapi.testclient import TestClient

from tests.conftest import BAND
from walkway.api import create_app


@pytest.fixture
def client():
    return TestClient(create_app())


def frame(cx: float, track_id: int = 1, **extra):
    return {
        "frame_width": 1000,
        "frame_height": 1000,
        "detections": [
            {"track_id": track_id, "cls": "person", "confidence": 0.9, "bbox": [cx - 30, 300, cx + 30, 500]}
        ],
        **extra,
    }


def test_health_and_openapi(client):
    assert client.get("/health").json()["status"] == "ok"
    spec = client.get("/openapi.json").json()
    assert "/v1/check" in spec["paths"] and "/v1/cameras/{camera_id}/frames" in spec["paths"]


def test_stateless_check(client):
    body = {**frame(800), "config": {"polygons": [BAND]}}
    res = client.post("/v1/check", json=body)
    assert res.status_code == 200
    data = res.json()
    assert data["violations"] == [1] and data["decisions"][0]["reason"] == "violation"


def test_camera_flow_confirms_then_alerts_once(client):
    assert client.post("/v1/cameras/cam-1/frames", json=frame(800)).status_code == 404
    assert client.put("/v1/cameras/cam-1/config", json={"polygons": [BAND]}).status_code == 200
    assert client.get("/v1/cameras/cam-1/config").json()["margin_ratio"] == 0.10
    alerts = [len(client.post("/v1/cameras/cam-1/frames", json=frame(800)).json()["alerts"]) for _ in range(5)]
    assert alerts == [0, 0, 1, 0, 0]
    assert client.post("/v1/cameras/cam-1/reset").status_code == 204
    assert client.delete("/v1/cameras/cam-1").status_code == 204
    assert client.get("/v1/cameras/cam-1/config").status_code == 404


def test_forklift_boxes_exempt_the_driver(client):
    client.put("/v1/cameras/cam-2/config", json={"polygons": [BAND]})
    forklift = {"track_id": 60, "cls": "forklift", "confidence": 0.8, "bbox": [700, 200, 900, 600]}
    data = client.post("/v1/cameras/cam-2/frames", json=frame(800, forklifts=[forklift])).json()
    assert data["violations"] == [] and data["decisions"][0]["reason"] == "exempt_forklift"


def test_invalid_payloads_are_rejected(client):
    too_few_points = {"polygons": [[[0.1, 0.1], [0.2, 0.2]]]}
    assert client.put("/v1/cameras/cam-3/config", json=too_few_points).status_code == 422
    bad_box = frame(800)
    bad_box["detections"][0]["bbox"] = [500, 500, 400, 400]
    assert client.post("/v1/check", json={**bad_box, "config": {"polygons": [BAND]}}).status_code == 422


def test_metrics_endpoint_exposes_counters(client):
    client.put("/v1/cameras/cam-m/config", json={"polygons": [BAND]})
    for _ in range(3):
        client.post("/v1/cameras/cam-m/frames", json=frame(800))
    text = client.get("/metrics").text
    assert 'walkway_frames_total{camera_id="cam-m"} 3.0' in text
    assert 'walkway_alerts_total{camera_id="cam-m"} 1.0' in text
    assert "walkway_check_duration_seconds_bucket" in text
