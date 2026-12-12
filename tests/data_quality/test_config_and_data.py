"""Data quality gates: configuration limits from the AAP backend validator and
integrity of the scenario dataset used by the pipeline."""

import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from pipeline.common import BUCKETS, load_scenarios
from walkway.schemas import Detection, WalkwayConfig

DATA = Path(__file__).resolve().parents[2] / "data" / "scenarios"
TRI = [[0.1, 0.1], [0.5, 0.1], [0.3, 0.6]]


def test_polygon_count_limit():
    WalkwayConfig(polygons=[TRI] * 10)
    with pytest.raises(ValidationError):
        WalkwayConfig(polygons=[TRI] * 11)


def test_polygon_point_limits():
    with pytest.raises(ValidationError):
        WalkwayConfig(polygons=[TRI[:2]])
    with pytest.raises(ValidationError):
        WalkwayConfig(polygons=[[[0.5, 0.5]] * 101])


def test_normalized_coordinates_must_be_in_range():
    with pytest.raises(ValidationError):
        WalkwayConfig(polygons=[[[0.1, 0.1], [1.5, 0.1], [0.3, 0.6]]])


@pytest.mark.parametrize("field,value", [("min_confidence", 0.05), ("margin_ratio", 0.6), ("margin_ratio", -0.1)])
def test_threshold_ranges(field, value):
    with pytest.raises(ValidationError):
        WalkwayConfig(polygons=[TRI], **{field: value})


def test_detection_rejects_degenerate_box_and_bad_confidence():
    with pytest.raises(ValidationError):
        Detection(track_id=1, confidence=0.9, bbox=(10, 10, 10, 50))
    with pytest.raises(ValidationError):
        Detection(track_id=1, confidence=1.2, bbox=(0, 0, 10, 50))


@pytest.mark.parametrize("split", ["train", "test"])
def test_scenario_files_are_valid_and_balanced(split):
    rows = load_scenarios(DATA / f"{split}.jsonl")
    assert len(rows) >= 300
    ids = [r["id"] for r in rows]
    assert len(ids) == len(set(ids)), "duplicate scenario ids"
    share = sum(r["label_violation"] for r in rows) / len(rows)
    assert 0.2 <= share <= 0.8, "labels are badly imbalanced"
    for bucket in BUCKETS:
        assert sum(r["distance_bucket"] == bucket for r in rows) >= 30, f"too few {bucket} samples"
    for r in rows:
        x1, y1, x2, y2 = r["detection"]["bbox"]
        assert x2 > x1 and y2 > y1 and y2 <= r["frame_height"]


def test_train_and_test_do_not_overlap():
    train = {r["id"] for r in load_scenarios(DATA / "train.jsonl")}
    test = {r["id"] for r in load_scenarios(DATA / "test.jsonl")}
    assert not train & test


def test_loader_rejects_rows_with_missing_keys(tmp_path):
    bad = tmp_path / "bad.jsonl"
    bad.write_text(json.dumps({"id": 1}) + "\n", encoding="utf-8")
    with pytest.raises(ValueError):
        load_scenarios(bad)
