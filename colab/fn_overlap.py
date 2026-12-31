"""False-negative overlap between detectors on PPE-Unified v1.1 test, and a WBF ensemble chosen on val.

  python colab/fn_overlap.py          # needs results/data_audit/v1.1 (labels) and the *_preds.json of each run

1. At each model's operating threshold (micro-F1 best on VAL, compare/pr_metrics.json) every test GT box is
   detected or missed (greedy matching, same class, IoU >= 0.5). For a pair A, B:
   both-miss, only-A-miss, only-B-miss, Jaccard of the two FN sets, the both-miss count expected if misses were
   independent (FN_A * FN_B / N), oracle recall of the union (upper bound for any box-level ensemble),
   and "missed at any score" (no detection >= 0.001 overlaps the box: not a threshold problem).
2. WBF (ensemble_boxes) of A and B: weights / iou_thr chosen by mAP@50 on VAL, then applied once to TEST;
   scored by pycocotools (maxDets 300) like the main table.
Writes results/data_audit/fn_overlap.json.
"""
import json
from collections import Counter
from itertools import combinations
from math import sqrt
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from ensemble_boxes import weighted_boxes_fusion
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

HERE = Path(__file__).resolve().parent
ROOT = HERE / "results" / "data_audit" / "v1.1"
RES = HERE / "results"
RUNS = {"YOLO26s f0": "h1_yolo26s_f0", "RF-DETR-S": "h2_rfdetr-s", "RT-DETR-L": "h2_rtdetr-l"}
names = yaml.safe_load(open(ROOT / "data.yaml", encoding="utf-8"))["names"]
names = [names[k] for k in sorted(names)] if isinstance(names, dict) else list(names)
NC = len(names)
man = pd.read_csv(ROOT / "manifest.csv")
size = pd.read_csv(ROOT / "sizes.csv").set_index("file")
thr = {k: v["val_best_thr"] for k, v in
       json.loads((RES / "compare" / "pr_metrics.json").read_text(encoding="utf-8"))["runs"].items()}


def gt_split(sp):
    files = sorted(man.loc[man.split == sp, "file"])
    imgs, anns = [], []
    for i, f in enumerate(files):
        W, H = int(size.at[f, "w"]), int(size.at[f, "h"])
        imgs.append({"id": i, "file_name": f, "width": W, "height": H})
        lp = ROOT / sp / "labels" / (Path(f).stem + ".txt")
        if not lp.exists(): continue
        for ln in lp.read_text(encoding="utf-8").splitlines():
            v = ln.split()
            if not v: continue
            c = int(v[0]); cx, cy, w, h = map(float, v[1:])
            x0, y0 = max(0.0, (cx - w / 2) * W), max(0.0, (cy - h / 2) * H)
            x1, y1 = min(float(W), (cx + w / 2) * W), min(float(H), (cy + h / 2) * H)
            if x1 - x0 <= 0 or y1 - y0 <= 0: continue
            anns.append({"id": len(anns) + 1, "image_id": i, "category_id": c, "bbox": [x0, y0, x1 - x0, y1 - y0],
                         "area": (x1 - x0) * (y1 - y0), "iscrowd": 0})
    return {"images": imgs, "annotations": anns,
            "categories": [{"id": k, "name": n} for k, n in enumerate(names)]}


def iou(b, gs):
    x0 = np.maximum(b[0], gs[:, 0]); y0 = np.maximum(b[1], gs[:, 1])
    x1 = np.minimum(b[0] + b[2], gs[:, 0] + gs[:, 2]); y1 = np.minimum(b[1] + b[3], gs[:, 1] + gs[:, 3])
    inter = np.clip(x1 - x0, 0, None) * np.clip(y1 - y0, 0, None)
    return inter / (b[2] * b[3] + gs[:, 2] * gs[:, 3] - inter)


def detected(gt, dets, th):
    """bool per GT annotation (in gt['annotations'] order): matched by a detection with score >= th."""
    by = {}
    for d in dets:
        if d["score"] >= th and 0 <= d["category_id"] < NC:
            by.setdefault((d["image_id"], d["category_id"]), []).append((d["score"], d["bbox"]))
    g_by = {}
    for k, a in enumerate(gt["annotations"]):
        g_by.setdefault((a["image_id"], a["category_id"]), []).append(k)
    hit = np.zeros(len(gt["annotations"]), bool)
    for key, ks in g_by.items():
        gs = np.array([gt["annotations"][k]["bbox"] for k in ks], float); used = np.zeros(len(ks), bool)
        for s, b in sorted(by.get(key, []), key=lambda t: -t[0])[:300]:
            o = iou(np.array(b, float), gs); o[used] = -1; j = int(o.argmax())
            if o[j] >= 0.5: used[j] = True
        hit[ks] = used
    return hit


def coco_map50(gt, dets):
    if not dets: return 0.0
    G = COCO(); G.dataset = gt; G.createIndex()
    D = G.loadRes(dets)
    E = COCOeval(G, D, "bbox"); E.params.maxDets = [1, 10, 300]
    import contextlib, io
    with contextlib.redirect_stdout(io.StringIO()):
        E.evaluate(); E.accumulate(); E.summarize()
    return float(E.stats[1])


def wbf(gt, A, B, w, iou_thr):
    """WBF per image; inputs are COCO dets (pixel xywh); output COCO dets, top 300 per image."""
    by = [{}, {}]
    for m, D in enumerate((A, B)):
        for d in D:
            if 0 <= d["category_id"] < NC: by[m].setdefault(d["image_id"], []).append(d)
    out = []
    for im in gt["images"]:
        W, H = im["width"], im["height"]
        bl, sl, ll = [], [], []
        for m in range(2):
            L = by[m].get(im["id"], [])
            bl.append([[max(0, d["bbox"][0] / W), max(0, d["bbox"][1] / H), min(1, (d["bbox"][0] + d["bbox"][2]) / W),
                        min(1, (d["bbox"][1] + d["bbox"][3]) / H)] for d in L])
            sl.append([d["score"] for d in L]); ll.append([d["category_id"] for d in L])
        if not any(bl): continue
        bx, sc, lb = weighted_boxes_fusion([b if b else np.zeros((0, 4)) for b in bl], sl, ll, weights=w,
                                           iou_thr=iou_thr, skip_box_thr=0.001)
        o = np.argsort(-sc)[:300]
        for k in o:
            x0, y0, x1, y1 = bx[k]
            out.append({"image_id": im["id"], "category_id": int(lb[k]), "score": float(sc[k]),
                        "bbox": [x0 * W, y0 * H, (x1 - x0) * W, (y1 - y0) * H]})
    return out


GT = {sp: gt_split(sp) for sp in ("val", "test")}
P = {(n, sp): json.loads((RES / t / f"{t}_v1.1_s0_{sp}_preds.json").read_text(encoding="utf-8"))
     for n, t in RUNS.items() for sp in ("val", "test")}
ann = GT["test"]["annotations"]
N = len(ann)
cls = np.array([a["category_id"] for a in ann])
src = man.set_index("file")["source"]
asrc = np.array([src[GT["test"]["images"][a["image_id"]]["file_name"]] for a in ann])
side = np.array([sqrt(a["area"]) * 640 / max(GT["test"]["images"][a["image_id"]]["width"],
                                             GT["test"]["images"][a["image_id"]]["height"]) for a in ann])
hit = {n: detected(GT["test"], P[(n, "test")], thr[t]) for n, t in RUNS.items()}
anyhit = {n: detected(GT["test"], P[(n, "test")], 0.001) for n in RUNS}
out = {"test_boxes": N, "thresholds_val": {n: thr[t] for n, t in RUNS.items()},
       "recall": {n: round(float(h.mean()), 4) for n, h in hit.items()},
       "missed_at_any_score": {n: int((~anyhit[n]).sum()) for n in RUNS}}

for a, b in combinations(RUNS, 2):
    fa, fb = ~hit[a], ~hit[b]
    both, oa, ob = int((fa & fb).sum()), int((fa & ~fb).sum()), int((~fa & fb).sum())
    r = {"FN_" + a: int(fa.sum()), "FN_" + b: int(fb.sum()), "both_miss": both, "only_" + a + "_miss": oa,
         "only_" + b + "_miss": ob, "jaccard_FN": round(both / (both + oa + ob), 3),
         "both_miss_if_independent": round(float(fa.sum() * fb.sum() / N), 1),
         "share_of_FN_A_also_missed_by_B": round(both / max(1, fa.sum()), 3),
         "oracle_union_recall": round(1 - both / N, 4),
         "best_single_recall": round(max(hit[a].mean(), hit[b].mean()), 4),
         "both_miss_at_any_score": int((~anyhit[a] & ~anyhit[b]).sum())}
    pc = {}
    for c in range(NC):
        m = cls == c
        if m.sum() == 0: continue
        pc[names[c]] = {"n": int(m.sum()), "both": int((fa & fb & m).sum()), "only_A": int((fa & ~fb & m).sum()),
                        "only_B": int((~fa & fb & m).sum())}
    r["per_class (A=%s, B=%s)" % (a, b)] = pc
    r["per_source"] = {s: {"n": int((asrc == s).sum()), "both": int((fa & fb & (asrc == s)).sum()),
                           "only_A": int((fa & ~fb & (asrc == s)).sum()), "only_B": int((~fa & fb & (asrc == s)).sum())}
                       for s in sorted(set(asrc))}
    r["per_size"] = {lab: {"n": int(m.sum()), "both": int((fa & fb & m).sum()), "only_A": int((fa & ~fb & m).sum()),
                           "only_B": int((~fa & fb & m).sum())}
                     for lab, m in (("<32px", side < 32), ("32-96px", (side >= 32) & (side < 96)), (">=96px", side >= 96))}
    out.setdefault("pairs", {})[f"{a} | {b}"] = r
    print(a, "|", b, {k: v for k, v in r.items() if not isinstance(v, dict)})

# ---- WBF ensemble: choose on val, apply once on test ----
single = {n: {"val": round(coco_map50(GT["val"], P[(n, "val")]), 4), "test": round(coco_map50(GT["test"], P[(n, "test")]), 4)}
          for n in RUNS}
out["single_map50"] = single
print("single", single)
for a, b in (("RF-DETR-S", "YOLO26s f0"), ("RF-DETR-S", "RT-DETR-L")):
    grid = []
    for w in ([1, 1], [2, 1], [3, 1]):
        for it in (0.55, 0.7):
            v = coco_map50(GT["val"], wbf(GT["val"], P[(a, "val")], P[(b, "val")], w, it))
            grid.append((v, w, it)); print(" val", a, b, w, it, round(v, 4))
    v, w, it = max(grid, key=lambda g: g[0])
    t = coco_map50(GT["test"], wbf(GT["test"], P[(a, "test")], P[(b, "test")], w, it))
    out.setdefault("wbf", {})[f"{a} + {b}"] = {"chosen_on_val": {"weights": w, "iou_thr": it, "val_map50": round(v, 4)},
                                              "test_map50": round(t, 4),
                                              "gain_vs_best_single_test": round(t - single[a]["test"], 4)}
    print("WBF", a, b, out["wbf"][f"{a} + {b}"])
(HERE / "results" / "data_audit" / "fn_overlap.json").write_text(json.dumps(out, indent=1, ensure_ascii=False),
                                                                 encoding="utf-8")
