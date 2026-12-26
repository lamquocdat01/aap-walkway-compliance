"""T5: score RF-DETR and YOLO26s on one test split with ONE evaluator, and compare them with a paired cluster
bootstrap (12-2026).

Why: Ultralytics `model.val` and pycocotools do not compute mAP identically, and RF-DETR reports pycocotools-style
COCO mAP. Putting the two side by side would compare evaluators as much as models. Here every model goes through
the same path:

  1. predictions = COCO detection lists (image_id, category_id, bbox xywh px, score), conf >= 0.001, <= 300 per
     image. RF-DETR lists come from the Kaggle notebook (results/preds/*_test.json, made by
     kaggle/make_t5_rfdetr_notebooks.py); YOLO weights given with --yolo are run here with Ultralytics predict
     (conf 0.001, iou 0.7, imgsz 640, max_det 300) and written in the same format.
  2. ground truth = scripts/yolo2coco.py on the same YOLO split (sorted file order; category_id = class index).
  3. point estimates = pycocotools (maxDets 300): AP50, AP50-95 and per-class AP50. These are the headline numbers.
  4. per-image matches in the format of scripts/e2pp_leaked_vs_clean.py (tp[N,10], conf[N], pred_cls[N],
     gt_cls[M], images in sorted order), saved as <out>/npz/<name>.npz, so e.g. a v1-fix RF-DETR run can be added
     to MODELS of scripts/e2pp_cluster_boot.py. Matching follows Ultralytics (class-aware, greedy on IoU, IoU
     0.50:0.95), AP uses 101-point interpolation; "matcher_map" in the output shows how close this is to (3).
  5. paired cluster bootstrap: groups = group_v11 of the PPE-Unified v1.1 manifest (whole near-duplicate groups are
     drawn with replacement; both models scored on the same draw). Delta = model - ref, mean AP over the classes
     with >= --min-gt boxes in the split; a draw lacking one of those classes is redrawn and counted.

Usage (v1.1 test, the headline comparison):
  python -u scripts/rfdetr_vs_yolo_eval.py --data $THS_DATASETS/PPE_SH17/PPE_Unified_v1.1 --split test
      --groups $THS_DATASETS/PPE_SH17/PPE_Unified_v1.1/manifest.csv
      --yolo yolo26s_s0=<t4 best.pt> --yolo yolo26s_s1=<t4 best.pt>
      --pred rfdetr-s_s0=results/t5/rfdetr-s/preds/t5_rfdetr-s_v1.1_s0_test.json --pred rfdetr-s_s1=...
      --ref yolo26s_s0 --out results/t5/eval_v11
  Run once more with --data .../PPE_Unified_v1fix (same --groups) for the v1-fix side and the inflation.
"""
import argparse
import contextlib
import io
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from yolo2coco import split_files, split_to_coco, yolo_names  # noqa: E402

IOUV = np.linspace(0.5, 0.95, 10)
MAX_DET = 300


# ------------------------------------------------------------------ predictions
def yolo_predict(weights, files, names, device, batch):
    from ultralytics import YOLO
    m = YOLO(weights)
    mn = [m.names[k] for k in sorted(m.names)]
    assert mn == names, f"{weights}: class order {mn} differs from data.yaml {names}"
    idx = {p.name: i for i, p in enumerate(files)}
    dets = []
    for r in m.predict(source=[str(p) for p in files], conf=0.001, iou=0.7, imgsz=640, max_det=MAX_DET,
                       device=device, batch=batch, stream=True, verbose=False):
        name = Path(r.path).name
        b = r.boxes
        for (x0, y0, x1, y1), s, c in zip(b.xyxy.cpu().numpy(), b.conf.cpu().numpy(), b.cls.cpu().numpy()):
            dets.append({"image_id": idx[name], "file_name": name, "category_id": int(c),
                         "bbox": [float(x0), float(y0), float(x1 - x0), float(y1 - y0)], "score": float(s)})
    return dets


def load_dets(path, files):
    """COCO detection list; re-keyed by file_name when present (robust to a different image_id order)."""
    dets = json.loads(Path(path).read_text(encoding="utf-8"))
    idx = {p.name: i for i, p in enumerate(files)}
    if dets and "file_name" in dets[0]:
        missing = {d["file_name"] for d in dets} - set(idx)
        assert not missing, f"{path}: {len(missing)} images not in this split, e.g. {sorted(missing)[:3]}"
        for d in dets:
            d["image_id"] = idx[d["file_name"]]
    else:
        assert all(0 <= d["image_id"] < len(files) for d in dets), f"{path}: image_id out of range"
    return dets


# ------------------------------------------------------------------ pycocotools
def coco_eval(gt, dets, names):
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval
    with contextlib.redirect_stdout(io.StringIO()):
        G = COCO()
        G.dataset = gt
        G.createIndex()
        D = G.loadRes(dets) if dets else COCO()
        E = COCOeval(G, D, "bbox")
        E.params.maxDets = [1, 10, MAX_DET]
        E.evaluate()
        E.accumulate()
        E.summarize()
    P = E.eval["precision"][:, :, :, 0, -1]           # [T, R, K] area=all, maxDets=300
    per = {}
    for k, cid in enumerate(E.params.catIds):
        p50, pall = P[0, :, k], P[:, :, k]
        per[names[cid]] = {"AP50": float(p50[p50 > -1].mean()) if (p50 > -1).any() else None,
                           "AP50_95": float(pall[pall > -1].mean()) if (pall > -1).any() else None}
    # E.stats[0] is looked up at maxDets=100 and reads -1 once maxDets is changed; take it from the array instead
    mean = lambda x: float(x[x > -1].mean()) if (x > -1).any() else 0.0
    return {"AP50": mean(P[0]), "AP50_95": mean(P), "per_class": per}


# ------------------------------------------------------------------ per-image matches (Ultralytics-style)
def box_iou(a, b):
    """a [N,4], b [M,4] xyxy -> [N,M]."""
    lt = np.maximum(a[:, None, :2], b[None, :, :2])
    rb = np.minimum(a[:, None, 2:], b[None, :, 2:])
    inter = np.clip(rb - lt, 0, None).prod(2)
    area = lambda x: (x[:, 2] - x[:, 0]) * (x[:, 3] - x[:, 1])
    return inter / (area(a)[:, None] + area(b)[None] - inter + 1e-9)


def match(gt_box, gt_cls, pr_box, pr_cls):
    """Ultralytics DetectionValidator.match_predictions (non-scipy branch)."""
    correct = np.zeros((len(pr_cls), len(IOUV)), bool)
    if not len(gt_cls) or not len(pr_cls):
        return correct
    iou = box_iou(gt_box, pr_box) * (gt_cls[:, None] == pr_cls[None, :])
    for i, t in enumerate(IOUV):
        m = np.array(np.nonzero(iou >= t)).T
        if len(m):
            if len(m) > 1:
                m = m[iou[m[:, 0], m[:, 1]].argsort()[::-1]]
                m = m[np.unique(m[:, 1], return_index=True)[1]]
                m = m[np.unique(m[:, 0], return_index=True)[1]]
            correct[m[:, 1], i] = True
    return correct


def per_image(gt, dets):
    n = len(gt["images"])
    G = [[] for _ in range(n)]
    for a in gt["annotations"]:
        G[a["image_id"]].append(a)
    D = [[] for _ in range(n)]
    for d in dets:
        D[d["image_id"]].append(d)
    xyxy = lambda b: [b[0], b[1], b[0] + b[2], b[1] + b[3]]
    out = []
    for i in range(n):
        d = sorted(D[i], key=lambda x: -x["score"])[:MAX_DET]
        gb = np.array([xyxy(a["bbox"]) for a in G[i]]).reshape(-1, 4)
        gc = np.array([a["category_id"] for a in G[i]], int)
        pb = np.array([xyxy(x["bbox"]) for x in d]).reshape(-1, 4)
        pc = np.array([x["category_id"] for x in d], int)
        conf = np.array([x["score"] for x in d], float)
        out.append((match(gb, gc, pb, pc), conf, pc, gc))
    return out


def compute_ap(rec, prec):
    """Ultralytics compute_ap, 101-point interpolation; rec/prec [n, T] -> AP [T]."""
    ap = np.zeros(rec.shape[1])
    x = np.linspace(0, 1, 101)
    for j in range(rec.shape[1]):
        mrec = np.concatenate(([0.0], rec[:, j], [1.0]))
        mpre = np.concatenate(([1.0], prec[:, j], [0.0]))
        mpre = np.flip(np.maximum.accumulate(np.flip(mpre)))
        ap[j] = _trapz(np.interp(x, mrec, mpre), x)
    return ap


_trapz = getattr(np, "trapezoid", None) or np.trapz  # numpy 2 renamed trapz


class Weighted:
    """mAP for a resample given as per-image multiplicities w; same arithmetic as concatenating k copies of an
    image (as scripts/e2pp_cluster_boot.py Weighted, without the Ultralytics import)."""

    def __init__(self, P, n_cls):
        img = np.concatenate([np.full(len(p[1]), i) for i, p in enumerate(P)]).astype(int)
        tp = np.concatenate([p[0].reshape(-1, len(IOUV)) for p in P]).astype(float)
        conf = np.concatenate([p[1] for p in P])
        pcl = np.concatenate([p[2] for p in P]).astype(int)
        self.C = np.stack([np.bincount(p[3].astype(int), minlength=n_cls) for p in P])
        self.cls = {}
        for c in range(n_cls):
            i = np.where(pcl == c)[0]
            o = i[np.argsort(-conf[i], kind="stable")]
            self.cls[c] = (img[o], tp[o])

    def ap(self, w, c):
        n_l = float((w * self.C[:, c]).sum())
        img, tp = self.cls[c]
        wp = w[img]
        m = wp > 0
        if n_l == 0 or not m.any():
            return np.zeros(len(IOUV))
        wp, tp = wp[m][:, None].astype(float), tp[m]
        tpc, fpc = (tp * wp).cumsum(0), ((1 - tp) * wp).cumsum(0)
        return compute_ap(tpc / (n_l + 1e-16), tpc / (tpc + fpc))

    def metric(self, w, classes):
        ap = np.stack([self.ap(w, c) for c in classes])
        return float(ap[:, 0].mean()), float(ap.mean())


def ci(b):
    return [round(float(x), 4) for x in np.percentile(b, [2.5, 97.5])]


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--data", required=True, help="YOLO root of the variant (PPE_Unified_v1.1 or _v1fix)")
    ap.add_argument("--split", default="test", choices=["val", "test"])
    ap.add_argument("--groups", help="manifest.csv with columns file, group_v11 (PPE-Unified v1.1). Without it the "
                                     "bootstrap falls back to single images (narrower, optimistic CIs)")
    ap.add_argument("--pred", action="append", default=[], help="name=coco_detections.json")
    ap.add_argument("--yolo", action="append", default=[], help="name=best.pt (Ultralytics predict is run here)")
    ap.add_argument("--ref", help="reference model for the paired deltas (default: first --yolo, else first --pred)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--boot", type=int, default=10_000)
    ap.add_argument("--min-gt", type=int, default=10)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--expect", help="images,boxes of the split, e.g. 1795,5114 for the v1-fix test split")
    a = ap.parse_args()
    out = Path(a.out)
    (out / "preds").mkdir(parents=True, exist_ok=True)
    (out / "npz").mkdir(parents=True, exist_ok=True)

    names = yolo_names(a.data)
    files = split_files(a.data, a.split)
    gt = split_to_coco(a.data, a.split, names)
    n_box = len(gt["annotations"])
    print(f"{a.data} / {a.split}: {len(files)} images, {n_box} boxes", flush=True)
    if a.expect:
        e = tuple(int(x) for x in a.expect.split(","))
        assert (len(files), n_box) == e, f"split has {len(files)}/{n_box}, expected {e}"

    specs = [(s.split("=", 1), "yolo") for s in a.yolo] + [(s.split("=", 1), "pred") for s in a.pred]
    assert specs, "give at least one --yolo or --pred"
    model_names = [n for (n, _), _ in specs]
    assert len(set(model_names)) == len(model_names), "model names must be unique"
    ref = a.ref or model_names[0]
    assert ref in model_names, f"--ref {ref} is not one of {model_names}"

    R = {"data": str(a.data), "split": a.split, "images": len(files), "boxes": n_box, "classes": names,
         "evaluator": "pycocotools bbox, maxDets 300 (headline); Ultralytics-style matcher + 101-pt AP (bootstrap)",
         "models": {}, "paired": {}}
    P = {}
    for (name, path), kind in specs:
        t0 = time.time()
        if kind == "yolo":
            cache = out / "preds" / f"{name}.json"
            if cache.exists():
                dets = load_dets(cache, files)
            else:
                dets = yolo_predict(path, files, names, a.device, a.batch)
                cache.write_text(json.dumps(dets), encoding="utf-8")
        else:
            dets = load_dets(path, files)
        dets = [d for d in dets if d["score"] >= 0.001]
        ce = coco_eval(gt, dets, names)
        P[name] = per_image(gt, dets)
        arr = np.empty(len(P[name]), dtype=object)
        arr[:] = P[name]
        W = Weighted(P[name], len(names))
        mm = W.metric(np.ones(len(files), int), [c for c in range(len(names)) if W.C[:, c].sum() > 0])
        np.savez_compressed(out / "npz" / f"{name}.npz", per_image=arr,
                            val=json.dumps({"mAP50": round(mm[0], 4), "mAP50_95": round(mm[1], 4)}))
        R["models"][name] = {"source": str(path), "n_dets": len(dets),
                             "coco": {"AP50": round(ce["AP50"], 4), "AP50_95": round(ce["AP50_95"], 4)},
                             "matcher_map": {"AP50": round(mm[0], 4), "AP50_95": round(mm[1], 4)},
                             "per_class_AP50": {k: (None if v["AP50"] is None else round(v["AP50"], 4))
                                                for k, v in ce["per_class"].items()}}
        print(f"{name}: COCO AP50 {ce['AP50']:.4f}  AP50-95 {ce['AP50_95']:.4f}  "
              f"(matcher {mm[0]:.4f}/{mm[1]:.4f}; {len(dets)} dets, {time.time() - t0:.0f}s)", flush=True)

    # ---- paired cluster bootstrap
    if a.groups:
        man = pd.read_csv(a.groups).set_index("file")["group_v11"]
        miss = [p.name for p in files if p.name not in man.index]
        assert not miss, f"{len(miss)} images of the split are not in {a.groups}, e.g. {miss[:3]}"
        g = np.array([man[p.name] for p in files])
        unit = "group_v11"
    else:
        print("WARNING: no --groups; bootstrap over single images (CIs too narrow on near-duplicate data)")
        g = np.arange(len(files))
        unit = "image"
    ug, gi = np.unique(g, return_inverse=True)
    C = np.stack([np.bincount(gc.astype(int), minlength=len(names)) for *_, gc in P[ref]])
    classes = [c for c in range(len(names)) if C[:, c].sum() >= a.min_gt]
    R["bootstrap"] = {"unit": unit, "n_units": int(len(ug)), "n_boot": a.boot, "seed": a.seed,
                      "classes": [names[c] for c in classes], "min_gt": a.min_gt}
    if a.boot > 0:
        Ws = {n: Weighted(P[n], len(names)) for n in model_names}
        rng = np.random.default_rng(a.seed)
        draws = {n: [] for n in model_names}
        redraw, t0 = 0, time.time()
        while len(draws[ref]) < a.boot:
            pick = rng.integers(0, len(ug), len(ug))
            wg = np.bincount(pick, minlength=len(ug))
            w = wg[gi]
            if ((w[:, None] * C).sum(0)[classes] == 0).any():
                redraw += 1
                continue
            for n in model_names:
                draws[n].append(Ws[n].metric(w, classes))
            k = len(draws[ref])
            if k == 20:
                print(f"bootstrap: est. {(time.time() - t0) / 20 * a.boot / 60:.1f} min", flush=True)
        R["bootstrap"]["redrawn"] = redraw
        D = {n: np.array(v) for n, v in draws.items()}
        for n in model_names:
            pt = Ws[n].metric(np.ones(len(files), int), classes)
            R["models"][n]["boot"] = {"AP50": round(pt[0], 4), "AP50_CI": ci(D[n][:, 0]),
                                      "AP50_95": round(pt[1], 4), "AP50_95_CI": ci(D[n][:, 1])}
        for n in model_names:
            if n == ref:
                continue
            d = D[n] - D[ref]
            pt = [R["models"][n]["boot"][k] - R["models"][ref]["boot"][k] for k in ("AP50", "AP50_95")]
            R["paired"][f"{n} - {ref}"] = {
                "dAP50": round(pt[0], 4), "dAP50_CI": ci(d[:, 0]), "P(dAP50<=0)": round(float((d[:, 0] <= 0).mean()), 4),
                "dAP50_95": round(pt[1], 4), "dAP50_95_CI": ci(d[:, 1]),
                "P(dAP50_95<=0)": round(float((d[:, 1] <= 0).mean()), 4)}
            print(n, "-", ref, json.dumps(R["paired"][f"{n} - {ref}"]), flush=True)

    (out / "summary.json").write_text(json.dumps(R, indent=1), encoding="utf-8")
    rows = [{"model": n, "AP50_coco": m["coco"]["AP50"], "AP50_95_coco": m["coco"]["AP50_95"],
             "AP50_matcher": m["matcher_map"]["AP50"], **{f"AP50_{k}": v for k, v in m["per_class_AP50"].items()}}
            for n, m in R["models"].items()]
    pd.DataFrame(rows).to_csv(out / "table.csv", index=False)
    print("written", out / "summary.json", out / "table.csv")


if __name__ == "__main__":
    main()
