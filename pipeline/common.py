"""Shared pipeline code: data loading, validation and metric computation."""

from __future__ import annotations

import json
from pathlib import Path

from walkway.checker import WalkwayChecker
from walkway.schemas import Detection, WalkwayConfig

REQUIRED_KEYS = {
    "id",
    "frame_width",
    "frame_height",
    "polygons",
    "detection",
    "label_violation",
    "distance_bucket",
}
BUCKETS = ("near", "mid", "far")


def load_scenarios(path: str | Path) -> list[dict]:
    """Ingest a JSONL scenario file and validate every row (data quality gate)."""
    rows = []
    with open(path, encoding="utf-8") as fh:
        for line_no, line in enumerate(fh, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            missing = REQUIRED_KEYS - row.keys()
            if missing:
                raise ValueError(f"{path}:{line_no}: missing keys {sorted(missing)}")
            if row["distance_bucket"] not in BUCKETS:
                raise ValueError(f"{path}:{line_no}: unknown distance_bucket")
            if not isinstance(row["label_violation"], bool):
                raise ValueError(f"{path}:{line_no}: label_violation must be a boolean")
            Detection(**row["detection"])  # raises on malformed boxes
            rows.append(row)
    if not rows:
        raise ValueError(f"{path}: no scenarios")
    return rows


def predict(rows: list[dict], margin_ratio: float, min_confidence: float) -> list[bool]:
    preds = []
    for row in rows:
        cfg = WalkwayConfig(
            polygons=row["polygons"], margin_ratio=margin_ratio, min_confidence=min_confidence
        )
        decisions = WalkwayChecker(cfg).process(
            [Detection(**row["detection"])], row["frame_width"], row["frame_height"]
        )
        preds.append(any(d.violation for d in decisions))
    return preds


def prf(labels: list[bool], preds: list[bool]) -> dict[str, float]:
    tp = sum(1 for y, p in zip(labels, preds, strict=True) if y and p)
    fp = sum(1 for y, p in zip(labels, preds, strict=True) if not y and p)
    fn = sum(1 for y, p in zip(labels, preds, strict=True) if y and not p)
    tn = sum(1 for y, p in zip(labels, preds, strict=True) if not y and not p)
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    fpr = fp / (fp + tn) if fp + tn else 0.0
    return {
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
        "false_positive_rate": round(fpr, 4),
        "support": len(labels),
    }


def evaluate(rows: list[dict], margin_ratio: float, min_confidence: float) -> dict:
    """Overall metrics plus a per-distance slice (fairness view: near vs far persons)."""
    labels = [r["label_violation"] for r in rows]
    preds = predict(rows, margin_ratio, min_confidence)
    result = {"overall": prf(labels, preds), "by_distance": {}}
    for bucket in BUCKETS:
        idx = [i for i, r in enumerate(rows) if r["distance_bucket"] == bucket]
        if idx:
            result["by_distance"][bucket] = prf([labels[i] for i in idx], [preds[i] for i in idx])
    recalls = [m["recall"] for m in result["by_distance"].values() if m["support"]]
    result["recall_gap"] = round(max(recalls) - min(recalls), 4) if recalls else 0.0
    return result
