"""Classification metrics of the 6 detectors: Accuracy, Precision, Recall, F1, AUC-ROC, Log loss (test, v1.1).

A detector outputs boxes, so the classification task is defined per image, as the compliance system uses it:
  * label  y = 1 if the image has at least one violation box (no_* class) in the ground truth, else 0
  * score  p = highest confidence of any predicted no_* box in the image (0 if none), used as P(violation)
  * Accuracy / Precision / Recall / F1: y_hat = p >= threshold; the threshold is the one chosen on VAL in
    pr_metrics.py (max micro-F1 of boxes), the same operating point as the box metrics; never tuned on test.
  * AUC-ROC and Log loss: threshold-free, from p (log loss clips p to [1e-7, 1 - 1e-7]).
Also reported: macro AUC-ROC / log loss over the 12 classes (multi-label: "image contains class c", score = max
confidence of class c), classes without a positive test image skipped.
  python colab/cls_metrics.py --data D:/tmp/ppe_v11/v1.1 --out colab/results/compare
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import accuracy_score, f1_score, log_loss, precision_score, recall_score, roc_auc_score

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "ppe" / "benchmark" / "scripts"))
from pr_metrics import RUNS, load  # noqa: E402
from yolo2coco import split_files, split_to_coco, yolo_names  # noqa: E402

EPS = 1e-7


def image_scores(dets, n_img, n_cls):
    s = np.zeros((n_img, n_cls))
    for d in dets:
        i, c = d["image_id"], d["category_id"]
        if c >= n_cls:
            continue  # RF-DETR emits a few ids outside 0..11 (19 of 538,500); pycocotools ignores them too
        s[i, c] = max(s[i, c], d["score"])
    return s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out")
    a = ap.parse_args()
    names = yolo_names(a.data)
    viol = [k for k, n in enumerate(names) if n.startswith("no_")]
    files = split_files(a.data, "test")
    gt = split_to_coco(a.data, "test", names)
    Y = np.zeros((len(files), len(names)), int)
    for an in gt["annotations"]:
        Y[an["image_id"], an["category_id"]] = 1
    y = Y[:, viol].max(1)
    thr = {k: r["val_best_thr"] for k, r in
           json.loads((HERE / "results/compare/pr_metrics.json").read_text(encoding="utf-8"))["runs"].items()}
    out = {}
    for _, model, frz, tag in RUNS:
        S = image_scores(load(HERE / "results" / tag / f"{tag}_v1.1_s0_test_preds.json", files), len(files),
                         len(names))
        p = S[:, viol].max(1)
        yh = (p >= thr[tag]).astype(int)
        pc = np.clip(p, EPS, 1 - EPS)
        cls = [c for c in range(len(names)) if 0 < Y[:, c].sum() < len(files)]
        out[tag] = {"model": model, "freeze": frz, "threshold": thr[tag], "n_test_images": len(files),
                    "n_pos": int(y.sum()), "n_neg": int((1 - y).sum()),
                    "accuracy": accuracy_score(y, yh), "precision": precision_score(y, yh),
                    "recall": recall_score(y, yh), "f1": f1_score(y, yh),
                    "auc_roc": roc_auc_score(y, p), "log_loss": log_loss(y, pc, labels=[0, 1]),
                    "macro_auc_12cls": float(np.mean([roc_auc_score(Y[:, c], S[:, c]) for c in cls])),
                    "macro_log_loss_12cls": float(np.mean([log_loss(Y[:, c], np.clip(S[:, c], EPS, 1 - EPS),
                                                                    labels=[0, 1]) for c in cls]))}
        r = out[tag]
        print(f"{tag:16s} thr {r['threshold']:.2f} acc {r['accuracy']:.4f} P {r['precision']:.4f} "
              f"R {r['recall']:.4f} F1 {r['f1']:.4f} AUC {r['auc_roc']:.4f} LL {r['log_loss']:.4f} "
              f"| 12cls AUC {r['macro_auc_12cls']:.4f} LL {r['macro_log_loss_12cls']:.4f}")
    if a.out:
        Path(a.out, "cls_metrics.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
        print("written", Path(a.out, "cls_metrics.json"))


if __name__ == "__main__":
    main()
