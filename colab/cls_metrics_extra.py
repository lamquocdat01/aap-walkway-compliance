"""Image-level metrics for the runs added after cls_metrics.py: 2 ablations (12 classes) and 2 helmet-only runs.

Same matcher, threshold rule and image-level definitions as pr_metrics.py / cls_metrics.py, in two views:
  * "all12": violation = any no_* box. Ablation runs, plus the 6 original runs as a check: these must reproduce
    cls_metrics.json exactly, otherwise the script stops.
  * "helmet": only helmet / no_helmet boxes count, violation = any no_helmet box. The 12-class runs are re-scored
    on this view (threshold re-chosen on VAL for the pair), the only fair comparison with the 2-class runs.
Paired image bootstrap (1,000 resamples, test only) for the 2-class minus 12-class differences.
  python colab/cls_metrics_extra.py --data D:/tmp/ppe_v11/v1.1 --out colab/results/compare
"""
import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from cls_metrics import EPS, image_scores
from pr_metrics import GRID, HERE, RUNS, at, load, match
from sklearn.metrics import accuracy_score, f1_score, log_loss, precision_score, recall_score, roc_auc_score
from yolo2coco import split_files, split_to_coco, yolo_names

OLD = [r[3] for r in RUNS]
ABL = ["d1_yolo26s_norfs", "d2_yolo26s_clspw"]
TWO = ["h3_yolo26s_2cls", "h3_rfdetr-s_2cls"]
PAIRS = [("h3_yolo26s_2cls", "h1_yolo26s_f0"), ("h3_rfdetr-s_2cls", "h2_rfdetr-s"),
         ("h3_rfdetr-s_2cls", "h3_yolo26s_2cls")]
METRICS = ("accuracy", "precision", "recall", "f1", "auc_roc", "log_loss")


def scores(y, p, thr):
    yh = p >= thr
    return {"accuracy": accuracy_score(y, yh), "precision": precision_score(y, yh, zero_division=0),
            "recall": recall_score(y, yh), "f1": f1_score(y, yh), "auc_roc": roc_auc_score(y, p),
            "log_loss": log_loss(y, np.clip(p, EPS, 1 - EPS), labels=[0, 1])}


def view(gts, dets, n_img, n_cls, viol):
    # matching is greedy by score, so boxes under the lowest grid threshold can never change a result: skip them
    m = {sp: match(gts[sp], [d for d in dets[sp] if d["score"] >= GRID[0]], n_img[sp], n_cls) for sp in gts}
    thr = float(GRID[int(np.argmax([at(m["val"], t, n_cls, viol)["F1"] for t in GRID]))])
    box = at(m["test"], thr, n_cls, viol)
    y = (m["test"][4][:, viol].sum(1) > 0).astype(int)
    p = image_scores(dets["test"], n_img["test"], n_cls)[:, viol].max(1)
    return {"threshold": thr, "n_pos": int(y.sum()), "n_neg": int((1 - y).sum()), **scores(y, p, thr),
            "img_counts": box["img_counts"],
            "box": {k: box[k] for k in ("TP", "FP", "FN", "P", "R", "F1", "det_acc")}}, y, p


def run(job):
    tag, gts, files, viol12, n12 = job
    n_img = {sp: len(files[sp]) for sp in files}
    dets = {sp: load(HERE / "results" / tag / f"{tag}_v1.1_s0_{sp}_preds.json", files[sp]) for sp in files}
    dets = {sp: [d for d in ds if d["category_id"] < n12] for sp, ds in dets.items()}
    out = {}
    if tag not in TWO:
        out["all12"] = view(gts, dets, n_img, n12, viol12)
    pair_gt = {sp: {"annotations": [a for a in g["annotations"] if a["category_id"] < 2]} for sp, g in gts.items()}
    pair = {sp: [d for d in ds if d["category_id"] < 2] for sp, ds in dets.items()}
    out["helmet"] = view(pair_gt, pair, n_img, 2, [1])
    return tag, out


def boot(job):
    y, pi, ti, pj, tj, n_boot = job
    d = []
    for ix in np.random.default_rng(0).integers(0, len(y), (n_boot, len(y))):
        si, sj = scores(y[ix], pi[ix], ti), scores(y[ix], pj[ix], tj)
        d.append([si[k] - sj[k] for k in METRICS])
    return np.percentile(d, [2.5, 97.5], axis=0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--boot", type=int, default=1000)
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    names = yolo_names(a.data)
    assert names[:2] == ["helmet", "no_helmet"], names
    viol = [k for k, n in enumerate(names) if n.startswith("no_")]
    files = {sp: split_files(a.data, sp) for sp in ("val", "test")}
    gts = {sp: {"annotations": split_to_coco(a.data, sp, names)["annotations"]} for sp in files}
    assert (len(files["test"]), len(gts["test"]["annotations"])) == (1795, 5216), "not the v1.1 test split"
    # big RF-DETR files first
    tags = sorted(OLD + ABL + TWO, key=lambda t: "detr" not in t)
    with ProcessPoolExecutor(a.workers) as ex:
        res = dict(ex.map(run, [(t, gts, files, viol, len(names)) for t in tags]))

    ref = json.loads((HERE / "results/compare/cls_metrics.json").read_text(encoding="utf-8"))
    for t in OLD:
        for k in ("threshold", *METRICS):
            assert abs(res[t]["all12"][0][k] - ref[t][k]) < 1e-9, (t, k, res[t]["all12"][0][k], ref[t][k])
    print("check: the 6 original runs reproduce cls_metrics.json exactly")

    out = {v: {t: res[t][v][0] for t in OLD + ABL + TWO if v in res[t]} for v in ("all12", "helmet")}
    out["helmet_paired_diff"] = {}
    H = {t: res[t]["helmet"] for t in res}
    with ProcessPoolExecutor(len(PAIRS)) as ex:
        cis = list(ex.map(boot, [(H[i][1], H[i][2], H[i][0]["threshold"], H[j][2], H[j][0]["threshold"], a.boot)
                                 for i, j in PAIRS]))
    for (i, j), (lo, hi) in zip(PAIRS, cis, strict=True):
        out["helmet_paired_diff"][f"{i} - {j}"] = {
            k: {"diff": H[i][0][k] - H[j][0][k], "ci95": [float(lo[q]), float(hi[q])]} for q, k in enumerate(METRICS)}
    for v in ("all12", "helmet"):
        for t, r in out[v].items():
            print(f"{v:6s} {t:17s} thr {r['threshold']:.2f} " + " ".join(f"{k} {r[k]:.4f}" for k in METRICS),
                  r["img_counts"], {k: round(x, 4) for k, x in r["box"].items()})
    for k, r in out["helmet_paired_diff"].items():
        print(k, {m: f"{x['diff']:+.4f} [{x['ci95'][0]:+.4f};{x['ci95'][1]:+.4f}]" for m, x in r.items()})
    f = Path(a.out, "cls_metrics_extra.json")
    f.write_text(json.dumps(out, indent=1), encoding="utf-8")
    print("written", f)


if __name__ == "__main__":
    main()
