"""Generate the labelled synthetic scenario set used for calibration and evaluation.

Why synthetic: factory footage cannot be published. Each scenario simulates one
person on a 1920x1080 frame with a known true foot position, a ground-truth
label (outside the allowed zone or not) and a noisy detector box. Detector
noise is relatively larger for small (far) persons, and a share of persons has
occluded legs; both are failure modes listed in the AAP walkway documentation.

Usage: python scripts/make_scenarios.py --out data/scenarios --n 1200 --seed 7
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import numpy as np

from walkway import geometry as geo

FRAME_W, FRAME_H = 1920, 1080
# One trapezoid walkway, similar in shape to a warehouse aisle seen from above.
WALKWAY = [[0.30, 0.95], [0.42, 0.20], [0.58, 0.20], [0.70, 0.95]]


def distance_bucket(height_px: float) -> str:
    if height_px >= 260:
        return "near"
    if height_px >= 140:
        return "mid"
    return "far"


def make_one(rng: random.Random, idx: int) -> dict:
    polygon = np.asarray(WALKWAY) * np.array([FRAME_W, FRAME_H])
    fy = rng.uniform(0.22, 0.93) * FRAME_H
    fx = rng.uniform(0.15, 0.85) * FRAME_W
    # perspective: persons lower in the frame are closer and therefore taller
    height = 90 + (fy / FRAME_H) ** 2 * 420 + rng.uniform(-15, 15)
    width = height * rng.uniform(0.32, 0.42)
    true_dist = geo.signed_distance((fx, fy), polygon)
    # ground truth: clearly outside the painted line (more than 4% of body height)
    label = bool(true_dist < -0.02 * height)
    # box jitter: relatively larger for small (far) persons
    sigma = 0.04 * height + 6.0
    ox, oy = rng.gauss(0, sigma * 0.6), rng.gauss(0, sigma)
    # known limitation: legs hidden behind goods pull the box bottom upwards
    occluded = rng.random() < 0.08
    if occluded:
        oy -= rng.uniform(0.10, 0.30) * height
    x1, x2 = fx - width / 2 + ox, fx + width / 2 + ox
    y2 = min(fy + oy, FRAME_H - 10)
    y1 = y2 - height
    return {
        "id": idx,
        "frame_width": FRAME_W,
        "frame_height": FRAME_H,
        "polygons": [WALKWAY],
        "detection": {
            "track_id": idx,
            "cls": "person",
            "confidence": round(min(0.99, max(0.2, rng.gauss(0.72, 0.15))), 3),
            "bbox": [round(v, 1) for v in (x1, y1, x2, y2)],
        },
        "true_foot": [round(fx, 1), round(fy, 1)],
        "label_violation": label,
        "distance_bucket": distance_bucket(height),
        "occluded": occluded,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/scenarios")
    ap.add_argument("--n", type=int, default=1200)
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()
    rng = random.Random(args.seed)
    rows = [make_one(rng, i) for i in range(args.n)]
    rng.shuffle(rows)
    cut = int(len(rows) * 0.6)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for name, part in (("train", rows[:cut]), ("test", rows[cut:])):
        with open(out / f"{name}.jsonl", "w", encoding="utf-8") as fh:
            for row in part:
                fh.write(json.dumps(row) + "\n")
        print(name, len(part), "violations:", sum(r["label_violation"] for r in part))


if __name__ == "__main__":
    main()
