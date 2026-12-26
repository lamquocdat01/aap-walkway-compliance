"""Precision / Recall / F1 / detection accuracy of every Colab run, from the saved COCO predictions (no GPU needed).

mAP (merged table) is threshold-free; a deployed detector runs at ONE confidence threshold, so this adds the
operating-point metrics, computed identically for YOLO26s, RT-DETR-L and RF-DETR-S:

  * matching: per image and class, greedy by score; TP if IoU >= 0.5 with an unmatched GT box of the same class,
    else FP; unmatched GT boxes are FN.
  * threshold: the confidence that maximises micro-F1 on **val**, applied unchanged to **test** (no tuning on test).
    A fixed threshold (--fixed, default 0.25) is reported too.
  * Precision = TP/(TP+FP), Recall = TP/(TP+FN), F1 = 2PR/(P+R): micro (all boxes) and macro (mean over classes).
  * "Accuracy": detection has no true negatives, so (TP+TN)/all is undefined for boxes. Reported instead:
    detection accuracy TP/(TP+FP+FN), and image-level compliance accuracy (image = violation if any no_* box),
    which does have TNs.

Ground truth: the yolo2coco converter the notebooks used (sorted file order; image_id = position).

Usage:
  python colab/pr_metrics.py --data D:/tmp/ppe_v11/v1.1 --out colab/results/compare
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "ppe" / "benchmark" / "scripts"))
from yolo2coco import split_files, split_to_coco, yolo_names  # noqa: E402

RUNS = [("Baseline", "YOLO26s", 0, "h1_yolo26s_f0"), ("1 (freeze)", "YOLO26s", 5, "h1_yolo26s_f5"),
        ("1 (freeze)", "YOLO26s", 11, "h1_yolo26s_f11"), ("1 (freeze)", "YOLO26s", 23, "h1_yolo26s_f23"),
        ("2 (transformer)", "RF-DETR-S", 0, "h2_rfdetr-s"), ("2 (transformer)", "RT-DETR-L", 0, "h2_rtdetr-l")]
IOU = 0.5
GRID = np.round(np.arange(0.05, 0.951, 0.01), 2)


def iou_xywh(a, b):
    """a [N,4], b [M,4] COCO xywh -> IoU [N,M]."""
    ax1, ay1, bx1, by1 = a[:, 0] + a[:, 2], a[:, 1] + a[:, 3], b[:, 0] + b[:, 2], b[:, 1] + b[:, 3]
    iw = np.clip(np.minimum(ax1[:, None], bx1[None]) - np.maximum(a[:, None, 0], b[None, :, 0]), 0, None)
    ih = np.clip(np.minimum(ay1[:, None], by1[None]) - np.maximum(a[:, None, 1], b[None, :, 1]), 0, None)
    inter = iw * ih
    return inter / (a[:, 2:].prod(1)[:, None] + b[:, 2:].prod(1)[None] - inter + 1e-9)


def match(gt, dets, n_img, n_cls):
    """-> (score, cls, img, tp) per detection, and the GT count per (img, cls)."""
    G, D = {}, {}
    for a in gt["annotations"]:
        G.setdefault((a["image_id"], a["category_id"]), []).append(a["bbox"])
    for d in dets:
        D.setdefault((d["image_id"], d["category_id"]), []).append((d["score"], d["bbox"]))
    gcount = np.zeros((n_img, n_cls), int)
    for (i, c), bs in G.items():
        gcount[i, c] = len(bs)
    S, C, IM, T = [], [], [], []
    for (i, c), ds in D.items():
        ds.sort(key=lambda x: -x[0])
        tp = np.zeros(len(ds), bool)
        g = np.array(G.get((i, c), []), float).reshape(-1, 4)
        if len(g):
            ious = iou_xywh(np.array([x[1] for x in ds], float), g)
            used = np.zeros(len(g), bool)
            for k in range(len(ds)):
                cand = np.where(~used & (ious[k] >= IOU))[0]
                if len(cand):
                    used[cand[ious[k, cand].argmax()]] = True
                    tp[k] = True
        S.append(np.array([x[0] for x in ds]))
        T.append(tp)
        C.append(np.full(len(ds), c))
        IM.append(np.full(len(ds), i))

    def cat(x, dt):
        return np.concatenate(x).astype(dt) if x else np.zeros(0, dt)
    return cat(S, float), cat(C, int), cat(IM, int), cat(T, bool), gcount


def at(m, thr, n_cls, viol):
    """All metrics of one matched split at one confidence threshold."""
    s, c, i, tp, gcount = m
    k = s >= thr
    TP = np.bincount(c[k & tp], minlength=n_cls)
    FP = np.bincount(c[k & ~tp], minlength=n_cls)
    FN = gcount.sum(0) - TP
    tpa, fpa, fna = TP.sum(), FP.sum(), FN.sum()
    P, R = tpa / max(tpa + fpa, 1), tpa / max(tpa + fna, 1)
    present = gcount.sum(0) > 0
    pc = np.where(TP + FP > 0, TP / np.maximum(TP + FP, 1), 0.0)
    rc = np.where(present, TP / np.maximum(TP + FN, 1), 0.0)
    fc = np.where(pc + rc > 0, 2 * pc * rc / np.maximum(pc + rc, 1e-9), 0.0)
    n_img = gcount.shape[0]
    gt_v = gcount[:, viol].sum(1) > 0
    pr_v = np.zeros(n_img, bool)
    pr_v[np.unique(i[k & np.isin(c, viol)])] = True
    itp, itn = int((gt_v & pr_v).sum()), int((~gt_v & ~pr_v).sum())
    ifp, ifn = int((~gt_v & pr_v).sum()), int((gt_v & ~pr_v).sum())
    return {"thr": float(thr), "TP": int(tpa), "FP": int(fpa), "FN": int(fna),
            "P": float(P), "R": float(R), "F1": float(2 * P * R / max(P + R, 1e-9)),
            "det_acc": float(tpa / max(tpa + fpa + fna, 1)),
            "macro_P": float(pc[present].mean()), "macro_R": float(rc[present].mean()),
            "macro_F1": float(fc[present].mean()),
            "per_class": {"P": pc.tolist(), "R": rc.tolist(), "F1": fc.tolist(), "n_gt": gcount.sum(0).tolist()},
            "img_acc": (itp + itn) / n_img, "img_P": itp / max(itp + ifp, 1), "img_R": itp / max(itp + ifn, 1),
            "img_counts": {"TP": itp, "TN": itn, "FP": ifp, "FN": ifn}}


def load(path, files):
    dets = json.loads(Path(path).read_text(encoding="utf-8"))
    idx = {p.name: k for k, p in enumerate(files)}
    if dets and "file_name" in dets[0]:
        for d in dets:
            d["image_id"] = idx[d["file_name"]]
    return dets


def markdown(out, names, fixed):
    def f(x):
        return f"{x:.4f}"
    L = ["Precision / Recall / F1 on PPE-Unified v1.1 test (1,795 images, 5,216 boxes), IoU 0.5. Threshold = the "
         "confidence that maximises micro-F1 on **val**, applied unchanged to test.", "",
         "| Direction | Model | Freeze | Thr (val) | Precision | Recall | F1 | Det. accuracy | macro-P | macro-R | "
         "macro-F1 | TP | FP | FN |", "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in out.values():
        t = r["test_at_val_thr"]
        L.append(f"| {r['direction']} | {r['model']} | {r['freeze']} | {r['val_best_thr']:.2f} | {f(t['P'])} | "
                 f"{f(t['R'])} | {f(t['F1'])} | {f(t['det_acc'])} | {f(t['macro_P'])} | {f(t['macro_R'])} | "
                 f"{f(t['macro_F1'])} | {t['TP']} | {t['FP']} | {t['FN']} |")
    L += ["", f"Same metrics at a fixed threshold {fixed}", "",
          "| Model | Freeze | Precision | Recall | F1 | Det. accuracy |", "|---|---|---|---|---|---|"]
    for r in out.values():
        t = r["test_at_fixed"]
        L.append(f"| {r['model']} | {r['freeze']} | {f(t['P'])} | {f(t['R'])} | {f(t['F1'])} | {f(t['det_acc'])} |")
    L += ["", "Image-level compliance (image = violation if it has any no_* box), at the val threshold", "",
          "| Model | Freeze | Accuracy | Precision (violation) | Recall (violation) | TP | TN | FP | FN |",
          "|---|---|---|---|---|---|---|---|---|"]
    for r in out.values():
        t, c = r["test_at_val_thr"], r["test_at_val_thr"]["img_counts"]
        L.append(f"| {r['model']} | {r['freeze']} | {f(t['img_acc'])} | {f(t['img_P'])} | {f(t['img_R'])} | "
                 f"{c['TP']} | {c['TN']} | {c['FP']} | {c['FN']} |")
    cols = [f"{r['model']} f{r['freeze']}" if r["model"] == "YOLO26s" else r["model"] for r in out.values()]
    n_gt = next(iter(out.values()))["test_at_val_thr"]["per_class"]["n_gt"]
    L += ["", "Per-class Precision / Recall on test at the val threshold (P / R)", "",
          "| Class | n GT | " + " | ".join(cols) + " |", "|---|---|" + "---|" * len(out)]
    for k, n in enumerate(names):
        cells = [f"{r['test_at_val_thr']['per_class']['P'][k]:.2f} / {r['test_at_val_thr']['per_class']['R'][k]:.2f}"
                 for r in out.values()]
        L.append(f"| {n} | {n_gt[k]} | " + " | ".join(cells) + " |")
    return "\n".join(L) + "\n"


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--data", required=True, help="YOLO root of PPE-Unified v1.1 (data.yaml, val/, test/)")
    ap.add_argument("--results", default=str(HERE / "results"))
    ap.add_argument("--fixed", type=float, default=0.25)
    ap.add_argument("--out", help="folder for pr_metrics.md / pr_metrics.json")
    a = ap.parse_args()
    names = yolo_names(a.data)
    viol = [k for k, n in enumerate(names) if n.startswith("no_")]
    gts, fls = {}, {}
    for sp in ("val", "test"):
        fls[sp] = split_files(a.data, sp)
        gts[sp] = split_to_coco(a.data, sp, names)
        print(f"{sp}: {len(fls[sp])} images, {len(gts[sp]['annotations'])} boxes", flush=True)
    assert (len(fls["test"]), len(gts["test"]["annotations"])) == (1795, 5216), "not the v1.1 test split"
    out = {}
    for direction, model, frz, tag in RUNS:
        m = {sp: match(gts[sp], load(Path(a.results) / tag / f"{tag}_v1.1_s0_{sp}_preds.json", fls[sp]),
                       len(fls[sp]), len(names)) for sp in ("val", "test")}
        best = float(GRID[int(np.argmax([at(m["val"], t, len(names), viol)["F1"] for t in GRID]))])
        out[tag] = {"direction": direction, "model": model, "freeze": frz, "val_best_thr": best,
                    "test_at_val_thr": at(m["test"], best, len(names), viol),
                    "test_at_fixed": at(m["test"], a.fixed, len(names), viol)}
        r = out[tag]["test_at_val_thr"]
        print(f"{tag:16s} thr {best:.2f}  P {r['P']:.4f}  R {r['R']:.4f}  F1 {r['F1']:.4f}  "
              f"det_acc {r['det_acc']:.4f}  img_acc {r['img_acc']:.4f}", flush=True)
    md = markdown(out, names, a.fixed)
    print(md)
    if a.out:
        o = Path(a.out)
        o.mkdir(parents=True, exist_ok=True)
        (o / "pr_metrics.md").write_text(md, encoding="utf-8")
        (o / "pr_metrics.json").write_text(json.dumps({"classes": names, "iou": IOU, "runs": out}, indent=1),
                                           encoding="utf-8")
        print("written", o / "pr_metrics.md", o / "pr_metrics.json")


if __name__ == "__main__":
    main()

