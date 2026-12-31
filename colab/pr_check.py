"""Sanity check: pycocotools AP50 of the saved test predictions must equal coco_AP50_test in state.json.

Proves that the local ground truth (yolo2coco on the downloaded split) and the image_id order of the saved
predictions are the ones the notebooks scored, before pr_metrics.py builds P/R/F1 on them.
  python colab/pr_check.py --data D:/tmp/ppe_v11/v1.1
"""
import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "ppe" / "benchmark" / "scripts"))
from pr_metrics import RUNS, load  # noqa: E402
from rfdetr_vs_yolo_eval import coco_eval  # noqa: E402
from yolo2coco import split_files, split_to_coco, yolo_names  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--data", required=True)
a = ap.parse_args()
names = yolo_names(a.data)
files = split_files(a.data, "test")
gt = split_to_coco(a.data, "test", names)
bad = 0
for *_, tag in RUNS:
    st = json.loads((HERE / "results" / tag / "state.json").read_text(encoding="utf-8"))[f"{tag}_v1.1_s0"]
    dets = [d for d in load(HERE / "results" / tag / f"{tag}_v1.1_s0_test_preds.json", files) if d["score"] >= 0.001]
    ce = coco_eval(gt, dets, names)
    ok = abs(ce["AP50"] - st["coco_AP50_test"]) < 5e-4
    bad += not ok
    verdict = "OK" if ok else "MISMATCH"
    print(f"{tag:16s} recomputed AP50 {ce['AP50']:.4f}  state.json {st['coco_AP50_test']:.4f}  {verdict}")
sys.exit(1 if bad else 0)
