"""Cases mirror the AAP test plan: inside/outside, margin, normalized polygons,
cut-off feet, COCO vehicle exemption, forklift exemption and its fail-safe."""

from tests.conftest import BAND, FRAME_H, FRAME_W, box, person
from walkway.checker import WalkwayChecker
from walkway.schemas import Reason, WalkwayConfig


def run(config, detections, provider=None):
    return WalkwayChecker(config).process(detections, FRAME_W, FRAME_H, provider)


def test_no_detections_or_no_polygons(config):
    assert run(config, []) == []
    assert run(WalkwayConfig(polygons=[]), [person(1, 900)]) == []


def test_inside_is_compliant(config):
    (d,) = run(config, [person(1, 500)])
    assert d.reason is Reason.COMPLIANT and not d.violation
    assert d.signed_distance_px == 100.0


def test_outside_is_violation_with_explanation(config):
    (d,) = run(config, [person(1, 800)])
    assert d.violation and d.reason is Reason.VIOLATION
    assert d.foot_point == (800.0, 500.0)
    assert d.signed_distance_px == -200.0 and d.margin_px == 20.0
    assert "outside zone 0" in d.explanation


def test_margin_scales_with_bbox_height(config):
    # 15 px outside the line: tolerated for a 200 px person (margin 20), not for a 100 px one (margin 10)
    (tall,) = run(config, [person(1, 615, h=200)])
    (small,) = run(config, [person(2, 615, h=100)])
    assert not tall.violation and small.violation


def test_pixel_polygon_gives_same_result():
    cfg = WalkwayConfig(polygons=[[[400, 0], [600, 0], [600, 1000], [400, 1000]]], coord_mode="pixel")
    (d,) = run(cfg, [person(1, 800)])
    assert d.violation


def test_inside_any_polygon_is_ok():
    second = [[0.7, 0.0], [0.9, 0.0], [0.9, 1.0], [0.7, 1.0]]
    (d,) = run(WalkwayConfig(polygons=[BAND, second]), [person(1, 800)])
    assert not d.violation and d.nearest_polygon == 1


def test_low_confidence_is_skipped(config):
    (d,) = run(config, [person(1, 800, conf=0.2)])
    assert d.reason is Reason.LOW_CONFIDENCE and not d.violation


def test_foot_cut_off_at_frame_bottom(config):
    (d,) = run(config, [person(1, 800, y2=FRAME_H - 1)])
    assert d.reason is Reason.FOOT_CUT_OFF and not d.violation


def test_person_inside_coco_vehicle_is_exempt(config):
    truck = box(50, "truck", 700, 200, 900, 600)
    (d,) = run(config, [person(1, 800), truck])
    assert d.reason is Reason.EXEMPT_VEHICLE


def test_person_next_to_vehicle_is_not_exempt(config):
    truck = box(50, "truck", 820, 200, 990, 600)
    (d,) = run(config, [person(1, 800), truck])
    assert d.violation


def test_forklift_driver_is_exempt(config):
    forklift = box(60, "forklift", 700, 200, 900, 600)
    (d,) = run(config, [person(1, 800)], lambda: [forklift])
    assert d.reason is Reason.EXEMPT_FORKLIFT and not d.violation


def test_forklift_model_runs_only_when_there_is_a_candidate(config):
    calls = []

    def provider():
        calls.append(1)
        return []

    run(config, [person(1, 500)], provider)
    assert calls == []
    run(config, [person(1, 800)], provider)
    assert calls == [1]


def test_forklift_model_failure_keeps_violation(config):
    def broken():
        raise RuntimeError("model crashed")

    (d,) = run(config, [person(1, 800)], broken)
    assert d.violation and d.reason is Reason.VIOLATION


def test_non_target_classes_get_no_decision(config):
    assert run(config, [box(9, "dog", 700, 300, 760, 400)]) == []
