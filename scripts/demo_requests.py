"""Replay a short synthetic walk against a running API and print the alerts.

A person walks from inside the allowed zone to outside it. The alert appears
on the third violating frame and only once.

Usage: python scripts/demo_requests.py --url http://localhost:8080
"""

from __future__ import annotations

import argparse
import json
import urllib.request

ZONE = [[0.30, 0.95], [0.42, 0.20], [0.58, 0.20], [0.70, 0.95]]


def call(url: str, method: str, body: dict) -> dict:
    req = urllib.request.Request(
        url, data=json.dumps(body).encode(), method=method, headers={"Content-Type": "application/json"}
    )
    with urllib.request.urlopen(req, timeout=5) as res:
        return json.loads(res.read() or b"{}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://localhost:8080")
    ap.add_argument("--camera", default="demo-cam")
    args = ap.parse_args()
    base = f"{args.url}/v1/cameras/{args.camera}"
    call(f"{base}/config", "PUT", {"polygons": [ZONE]})
    for step, cx in enumerate(range(960, 1700, 80)):
        frame = {
            "frame_width": 1920,
            "frame_height": 1080,
            "detections": [
                {"track_id": 1, "cls": "person", "confidence": 0.88, "bbox": [cx - 45, 520, cx + 45, 800]}
            ],
        }
        res = call(f"{base}/frames", "POST", frame)
        d = res["decisions"][0]
        print(f"frame {step}: x={cx} {d['reason']:<10} dist={d['signed_distance_px']:>8} alerts={len(res['alerts'])}")
        for alert in res["alerts"]:
            print("  ALERT:", alert["message"], "| track", alert["track_id"])


if __name__ == "__main__":
    main()
