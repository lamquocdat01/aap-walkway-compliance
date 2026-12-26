"""Epochs trained and best val epoch of every Ultralytics run (results.csv), as selected by Ultralytics fitness.

Ultralytics 8.4 keeps best.pt by fitness = mAP50-95(B) on val, so the best epoch is the arg-max of that column.
  python colab/best_epochs.py
"""
import csv
from pathlib import Path

R = Path(__file__).resolve().parent / "results"
for tag in ["h1_yolo26s_f0", "h1_yolo26s_f5", "h1_yolo26s_f11", "h1_yolo26s_f23", "h2_rtdetr-l"]:
    with open(R / tag / f"{tag}_v1.1_s0_results.csv", newline="", encoding="utf-8") as f:
        rows = [{k.strip(): v for k, v in r.items()} for r in csv.DictReader(f)]
    ep = [int(float(r["epoch"])) for r in rows]
    m = [float(r["metrics/mAP50-95(B)"]) for r in rows]
    b = max(range(len(m)), key=m.__getitem__)
    print(f"{tag:16s} epochs {len(ep)} (last {ep[-1]})  best epoch {ep[b]}  val mAP50-95 {m[b]:.4f}")
