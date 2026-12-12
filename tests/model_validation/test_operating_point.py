"""Model validation gates on the held-out split.

Thresholds follow the AAP production-readiness criterion (precision >= 95%)
plus a recall floor and a fairness check across person distance.
"""

import json
from pathlib import Path

import pytest

from pipeline.common import evaluate, load_scenarios

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture(scope="module")
def result():
    params = json.loads((ROOT / "models" / "walkway_params.json").read_text(encoding="utf-8"))
    rows = load_scenarios(ROOT / "data" / "scenarios" / "test.jsonl")
    return evaluate(rows, params["margin_ratio"], params["min_confidence"])


def test_precision_meets_readiness_criterion(result):
    assert result["overall"]["precision"] >= 0.95


def test_recall_floor(result):
    assert result["overall"]["recall"] >= 0.90


def test_false_positive_rate(result):
    assert result["overall"]["false_positive_rate"] <= 0.05


def test_recall_is_similar_for_near_and_far_persons(result):
    assert result["recall_gap"] <= 0.10, result["by_distance"]


def test_calibrated_parameters_are_within_validated_ranges():
    params = json.loads((ROOT / "models" / "walkway_params.json").read_text(encoding="utf-8"))
    assert 0.0 <= params["margin_ratio"] <= 0.5
    assert 0.1 <= params["min_confidence"] <= 1.0
