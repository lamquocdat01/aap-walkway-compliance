"""Data audit of PPE-Unified v1.1 on the labels shipped by notebooks/data_audit.ipynb (no images needed).

  python colab/data_audit.py            # reads results/data_audit/v1.1 (extracted labels_v11.tar.gz)

Writes results/data_audit/audit.json and prints a short summary:
  A  label counts: label lines vs boxes kept by yolo2coco (the 1-box gap), duplicate rows, degenerate boxes
  B  rare-class images counted directly + RFS copies recomputed (expected +1,923)
  C  own COCO-style AP50 (101-point, maxDets 300 per image and class, greedy IoU >= 0.5); checked against the
     pycocotools mAP50 of compare/cls_metrics; image-level bootstrap 95% CI and paired differences
  D  AP50 per image source (a / b / c)
  E  box size (longest side resized to 640): share of small boxes per class, recall by size at the val threshold
Image ids follow yolo2coco: images of a split sorted by file name, id = position.
"""
import json
import sys
from collections import Counter
from math import sqrt
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

HERE = Path(__file__).resolve().parent
ROOT = HERE / "results" / "data_audit" / "v1.1"
RES = HERE / "results"
RUNS = {"YOLO26s f0": "h1_yolo26s_f0", "YOLO26s f5": "h1_yolo26s_f5", "YOLO26s f11": "h1_yolo26s_f11",
        "YOLO26s f23": "h1_yolo26s_f23", "RF-DETR-S": "h2_rfdetr-s", "RT-DETR-L": "h2_rtdetr-l",
        "YOLO26s no-RFS": "d1_yolo26s_norfs", "YOLO26s RFS+cls_pw0.5": "d2_yolo26s_clspw"}
B = int(sys.argv[1]) if len(sys.argv) > 1 else 1000
rng = np.random.default_rng(0)

names = yaml.safe_load(open(ROOT / "data.yaml", encoding="utf-8"))["names"]
names = [names[k] for k in sorted(names)] if isinstance(names, dict) else list(names)
NC = len(names)
man = pd.read_csv(ROOT / "manifest.csv")
size = pd.read_csv(ROOT / "sizes.csv").set_index("file")


def split_gt(sp):
    """files, per-image list of (cls, x, y, w, h) in pixels; same clipping/dropping rule as yolo2coco."""
    files = sorted(man.loc[man.split == sp, "file"])
    gt, raw = [], Counter()
    for f in files:
        W, H = size.at[f, "w"], size.at[f, "h"]
        lp = ROOT / sp / "labels" / (Path(f).stem + ".txt")
        g = []
        lines = [l.split() for l in lp.read_text(encoding="utf-8").splitlines() if l.split()] if lp.exists() else []
        raw["lines"] += len(lines)
        raw["dup_lines"] += len(lines) - len({tuple(l) for l in lines})
        for v in lines:
            c = int(v[0]); cx, cy, w, h = map(float, v[1:])
            x0, y0 = max(0.0, (cx - w / 2) * W), max(0.0, (cy - h / 2) * H)
            x1, y1 = min(float(W), (cx + w / 2) * W), min(float(H), (cy + h / 2) * H)
            if x1 - x0 <= 0 or y1 - y0 <= 0:
                raw["degenerate"] += 1; continue
            g.append((c, x0, y0, x1 - x0, y1 - y0))
        gt.append(g)
    return files, gt, raw


out = {}
# ---------------- A: label counts ----------------
G = {}
for sp in ("train", "val", "test"):
    files, gt, raw = split_gt(sp)
    G[sp] = (files, gt)
    kept = sum(len(g) for g in gt)
    out.setdefault("A_label_counts", {})[sp] = {"images": len(files), "label_lines": raw["lines"], "kept_boxes": kept,
                                                "degenerate_dropped": raw["degenerate"],
                                                "duplicate_lines": raw["dup_lines"],
                                                "manifest_n_boxes": int(man.loc[man.split == sp, "n_boxes"].sum())}

# ---------------- B: rare classes counted directly + RFS recomputed ----------------
files, gt = G["train"]
n = len(files)
img_cls = [set(c for c, *_ in g) for g in gt]
f_c = {c: sum(c in s for s in img_cls) / n for c in range(NC)}
r_c = {c: max(1.0, sqrt(0.15 / max(f, 1e-6))) for c, f in f_c.items()}
copies, rare_imgs = 0, 0
per_cls_img = Counter()
for s in img_cls:
    if not s: continue
    r = min(4, max(r_c[c] for c in s))
    if r < 1.5: continue
    rare_imgs += 1; copies += int(round(r)) - 1
rare = [names[c] for c in range(NC) if r_c[c] >= 1.5]
out["B_rare"] = {"rare_classes(r_c>=1.5)": rare, "train_images_with_rare_class": rare_imgs, "train_images": n,
                 "rfs_copies_recomputed": copies,
                 "images_per_rare_class": {names[c]: sum(c in s for s in img_cls) for c in range(NC) if r_c[c] >= 1.5}}


# ---------------- C: own AP50 + bootstrap ----------------
def iou(b, gs):
    x0 = np.maximum(b[0], gs[:, 0]); y0 = np.maximum(b[1], gs[:, 1])
    x1 = np.minimum(b[0] + b[2], gs[:, 0] + gs[:, 2]); y1 = np.minimum(b[1] + b[3], gs[:, 1] + gs[:, 3])
    inter = np.clip(x1 - x0, 0, None) * np.clip(y1 - y0, 0, None)
    return inter / (b[2] * b[3] + gs[:, 2] * gs[:, 3] - inter)


tfiles, tgt = G["test"]
NI = len(tfiles)
ngt = np.zeros((NI, NC))
for i, g in enumerate(tgt):
    for c, *_ in g: ngt[i, c] += 1
src = man.set_index("file").loc[tfiles, "source"].to_numpy()


def match(dets):
    """per class: arrays (score, tp, image) of all detections, COCO greedy matching at IoU 0.5, maxDets 300."""
    by = {}
    for d in dets:
        c = d["category_id"]
        if 0 <= c < NC: by.setdefault((d["image_id"], c), []).append((d["score"], d["bbox"]))
    res = {c: ([], [], []) for c in range(NC)}
    gtb = {}
    for i, g in enumerate(tgt):
        for c, *b in g: gtb.setdefault((i, c), []).append(b)
    for (i, c), L in by.items():
        L.sort(key=lambda t: -t[0]); L = L[:300]
        gs = np.array(gtb.get((i, c), []), float).reshape(-1, 4)
        used = np.zeros(len(gs), bool)
        for s, b in L:
            tp = 0
            if len(gs):
                o = iou(np.array(b, float), gs); o[used] = -1
                j = int(o.argmax())
                if o[j] >= 0.5: used[j] = True; tp = 1
            res[c][0].append(s); res[c][1].append(tp); res[c][2].append(i)
    out_ = {}
    for c, (s, t, im) in res.items():
        o = np.argsort(-np.array(s), kind="mergesort")
        out_[c] = (np.array(s)[o], np.array(t)[o], np.array(im, int)[o])
    return out_


RP = np.linspace(0, 1, 101)


def ap(tp, w_det, n_gt):
    if n_gt <= 0: return np.nan
    if len(tp) == 0: return 0.0
    ctp = np.cumsum(tp * w_det); cfp = np.cumsum((1 - tp) * w_det)
    rec = ctp / n_gt; prec = ctp / np.maximum(ctp + cfp, 1e-12)
    prec = np.maximum.accumulate(prec[::-1])[::-1]
    k = np.searchsorted(rec, RP, side="left")
    return float(np.where(k < len(prec), prec[np.minimum(k, len(prec) - 1)], 0).mean())


def mAP(M, w_img, classes=range(NC), fill=None):
    """fill: per-class AP of the full test set, used for a class absent from a bootstrap resample, so that every
    resample averages the same 12 classes (no_boots is in only 3 test images: 5.6% of resamples miss it)."""
    aps = []
    for c in classes:
        s, t, im = M[c]
        a = ap(t, w_img[im], float((ngt[:, c] * w_img).sum()))
        if fill is not None and np.isnan(a): a = fill[c]
        aps.append(a)
    return np.nanmean(aps), aps


cls_ref = json.loads((RES / "compare" / "cls_metrics.json").read_text(encoding="utf-8")) \
    if (RES / "compare" / "cls_metrics.json").exists() else {}
W = rng.multinomial(NI, np.ones(NI) / NI, size=B).astype(float)  # same resamples for every model (paired)
M_all, boot = {}, {}
for name, tag in RUNS.items():
    p = RES / tag / f"{tag}_v1.1_s0_test_preds.json"
    if not p.exists(): continue
    M = match(json.loads(p.read_text(encoding="utf-8")))
    M_all[name] = M
    m, aps = mAP(M, np.ones(NI))
    bs = np.array([mAP(M, w, fill=aps)[0] for w in W])
    boot[name] = bs
    st = json.loads((RES / tag / "state.json").read_text(encoding="utf-8"))
    st = next(iter(st.values()))
    out.setdefault("C_map50", {})[name] = {
        "own_AP50": round(m, 4), "pycocotools_AP50": st.get("coco_AP50_test"),
        "CI95": [round(float(np.percentile(bs, 2.5)), 4), round(float(np.percentile(bs, 97.5)), 4)],
        "AP50_per_class": {names[c]: (None if np.isnan(a) else round(a, 4)) for c, a in enumerate(aps)}}
    print(name, out["C_map50"][name]["own_AP50"], "pycoco", st.get("coco_AP50_test"), out["C_map50"][name]["CI95"])
pairs = [("RF-DETR-S", "YOLO26s f0"), ("RF-DETR-S", "RT-DETR-L"), ("RT-DETR-L", "YOLO26s f0"),
         ("YOLO26s f5", "YOLO26s f0"), ("YOLO26s f11", "YOLO26s f0"), ("YOLO26s f0", "YOLO26s no-RFS"),
         ("YOLO26s RFS+cls_pw0.5", "YOLO26s f0")]
for a, b in pairs:
    if a in boot and b in boot:
        d = boot[a] - boot[b]
        out.setdefault("C_paired_diff", {})[f"{a} - {b}"] = {
            "diff": round(out["C_map50"][a]["own_AP50"] - out["C_map50"][b]["own_AP50"], 4),
            "CI95": [round(float(np.percentile(d, 2.5)), 4), round(float(np.percentile(d, 97.5)), 4)],
            "P(diff<=0)": round(float((d <= 0).mean()), 4)}
# per-class CI for the rare classes (RF-DETR and YOLO f0)
for name in ("YOLO26s f0", "RF-DETR-S", "YOLO26s no-RFS", "YOLO26s RFS+cls_pw0.5"):
    if name not in M_all: continue
    for cn in ("no_boots", "boots", "mask", "no_mask", "no_vest"):
        c = names.index(cn)
        s, t, im = M_all[name][c]
        bs = [ap(t, w[im], float((ngt[:, c] * w).sum())) for w in W[:300]]
        out.setdefault("C_rare_class_CI", {}).setdefault(name, {})[cn] = {
            "test_boxes": int(ngt[:, c].sum()), "AP50": out["C_map50"][name]["AP50_per_class"][cn],
            "CI95": [round(float(np.nanpercentile(bs, 2.5)), 3), round(float(np.nanpercentile(bs, 97.5)), 3)]}

# ---------------- D: AP50 per source ----------------
for name, M in M_all.items():
    for s_ in sorted(set(src)):
        w = (src == s_).astype(float)
        m, aps = mAP(M, w)
        out.setdefault("D_AP50_per_source", {}).setdefault(name, {})[s_] = round(m, 4)
out["D_test_per_source"] = {s_: {"images": int((src == s_).sum()), "boxes": int(ngt[src == s_].sum())}
                            for s_ in sorted(set(src))}
for name in ("YOLO26s f0", "RF-DETR-S"):
    if name in M_all:
        for s_ in sorted(set(src)):
            _, aps = mAP(M_all[name], (src == s_).astype(float))
            out.setdefault("D_AP50_per_source_class", {}).setdefault(name, {})[s_] = {
                names[c]: (None if np.isnan(a) else round(a, 3)) for c, a in enumerate(aps)}

# ---------------- E: box size ----------------
def side640(f, w, h):
    W_, H_ = size.at[f, "w"], size.at[f, "h"]
    k = 640 / max(W_, H_)
    return sqrt(w * h) * k


bins = [0, 16, 32, 96, 1e9]
lab = ["<16px", "16-32px", "32-96px", ">=96px"]
for sp in ("train", "test"):
    files, gt = G[sp]
    rows = [(names[c], side640(files[i], w, h)) for i, g in enumerate(gt) for c, x, y, w, h in g]
    df = pd.DataFrame(rows, columns=["cls", "side"])
    df["bin"] = pd.cut(df.side, bins, labels=lab, right=False)
    t = df.groupby("cls").agg(n=("side", "size"), median_side=("side", "median"))
    t["small<32px_%"] = df.groupby("cls").side.apply(lambda s: round(100 * (s < 32).mean(), 1))
    out.setdefault("E_box_size_at_640", {})[sp] = t.round(1).reset_index().to_dict("records")
# recall by size bucket at the val threshold (pr_metrics.json)
thr = json.loads((RES / "compare" / "pr_metrics.json").read_text(encoding="utf-8"))["runs"]
for name in ("YOLO26s f0", "RF-DETR-S", "RT-DETR-L"):
    tag = RUNS[name]
    if name not in M_all or tag not in thr: continue
    th = thr[tag]["val_best_thr"]
    dets = json.loads((RES / tag / f"{tag}_v1.1_s0_test_preds.json").read_text(encoding="utf-8"))
    by = {}
    for d in dets:
        if d["score"] >= th and 0 <= d["category_id"] < NC:
            by.setdefault((d["image_id"], d["category_id"]), []).append((d["score"], d["bbox"]))
    hit = Counter(); tot = Counter()
    for i, g in enumerate(tgt):
        per = {}
        for c, *b in g: per.setdefault(c, []).append(b)
        for c, gl in per.items():
            gs = np.array(gl, float); used = np.zeros(len(gs), bool)
            for s, b in sorted(by.get((i, c), []), key=lambda t: -t[0]):
                o = iou(np.array(b, float), gs); o[used] = -1; j = int(o.argmax())
                if o[j] >= 0.5: used[j] = True
            for k, b in enumerate(gl):
                bn = lab[np.searchsorted(bins, side640(tfiles[i], b[2], b[3]), side="right") - 1]
                tot[bn] += 1; hit[bn] += used[k]
    out.setdefault("E_recall_by_size_at_val_thr", {})[name] = {
        bn: {"boxes": tot[bn], "recall": round(hit[bn] / tot[bn], 3)} for bn in lab if tot[bn]}

(HERE / "results" / "data_audit" / "audit.json").write_text(json.dumps(out, indent=1, ensure_ascii=False),
                                                           encoding="utf-8")
print(json.dumps({k: v for k, v in out.items() if k in ("A_label_counts", "B_rare", "C_paired_diff",
                                                        "D_AP50_per_source", "E_recall_by_size_at_val_thr")},
                 indent=1, ensure_ascii=False))
