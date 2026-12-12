"""E2'' re-analysis with a group (cluster) bootstrap (P7B, 17-11-2026). Inference is NOT re-run: the per-image
matches cached by scripts/e2pp_leaked_vs_clean.py (one Ultralytics test-split validation per model) are reused.

Groups = group_v11 of the PPE-Unified v1.1 manifest (connected components of exact U 2a U 2b at the operating
point, theta 0.98, tau 0, k 2). Copy edge = exact or 2a (in FAISS top-5 and cos >= 0.98, or flip-invariant pHash
<= 0), from the audit_v2 cross-split edge list of v1-fix.

Subsets of the v1-fix test split (v1 split, corrected labels):
  v5 definition (as printed in v5.0): leaked_tv  = group also has v1-fix train OR val images; clean_tv = rest;
                                      copy_tv    = image has a copy edge to a train or val image; nocopy_tv = rest.
  P7B definition (train only):        leaked     = group also has v1-fix TRAIN images; clean = rest;
                                      leaked_2a  = leaked group that contains a train-test copy edge;
                                      leaked_2b  = leaked group whose train-test contact has no copy edge
                                                   (sequence/2b and within-split chains only);
                                      copy_in / nocopy_in = leaked images with / without their own copy edge to a
                                                   train image (nested comparison inside group-leaked images).
Comparisons: mean AP over the classes with >= MIN_GT boxes in both subsets. 95 % CI from N_BOOT cluster bootstrap
resamples (groups drawn with replacement within a subset; a resample lacking a compared class is redrawn and
counted). Disjoint subsets are resampled independently; the nested pair is resampled jointly (groups of the
leaked set drawn once, both metrics on the same draw).

usage: python -u scripts/e2pp_cluster_boot.py --out results/e2pp/e2pp_cluster.json [--paper <latex_source>]
"""
import argparse
import json
import multiprocessing as mp
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
import psutil

REPO = Path(__file__).resolve().parents[1]
DS = Path(os.environ.get("THS_DATASETS", "D:/Datasets"))
V1FIX, V11 = DS / "PPE_SH17" / "PPE_Unified_v1fix", DS / "PPE_SH17" / "PPE_Unified_v1.1"
# per-image matches written by scripts/e2pp_leaked_vs_clean.py; a copy ships in the repository
CACHE = REPO / "results" / "e2pp" / "predictions"
if not CACHE.exists():
    CACHE = DS / "_derived" / "ppe_unified" / "e2pp"
EDGES = REPO / "results" / "audit_v2" / "edges_cross_split_ppeu_fix.csv"  # produced by audit_v2 (not tracked)
MODELS = {"yolo26s_s0": "t4_yolo26s_v1fix_s0.npz", "yolo26s_s1": "t4_yolo26s_v1fix_s1.npz",
          "rtdetr-l_s0": "t4_rtdetr-l_v1fix_s0.npz"}
MIN_GT, N_BOOT, SEED = 10, 10_000, 0
PAIRS = [("leaked_tv", "clean_tv", False), ("copy_tv", "nocopy_tv", False), ("leaked", "clean", False),
         ("leaked_2b", "clean", False), ("leaked_2a", "clean", False), ("copy_in", "nocopy_in", True)]


def subsets():
    split = pd.read_csv(V1FIX / "manifest.csv").set_index("file")["split"]
    group = pd.read_csv(V11 / "manifest.csv").set_index("file")["group_v11"]
    files = sorted((V1FIX / "test" / "images").iterdir())
    names = [f.name for f in files]
    g = np.array([group[n] for n in names])
    g_tr = set(group[split[split == "train"].index]); g_va = set(group[split[split == "val"].index])
    e = pd.read_csv(EDGES)
    copy = (e.in_knn & (e.cos >= 0.98)) | (e.ph <= 0) | e.exact
    ec = e[copy]
    nm = lambda s: s.split("/")[-1]
    copy_tv = {nm(x) for x in pd.concat([ec.loc[ec.split_pair.str.contains("test"), "a"],
                                         ec.loc[ec.split_pair.str.contains("test"), "b"]]) if x.startswith("test/")}
    tt = ec[ec.split_pair == "train-test"]
    copy_tr = {nm(x) for x in pd.concat([tt.a, tt.b]) if x.startswith("test/")}
    g_copy = {group[nm(x)] for x in pd.concat([tt.a, tt.b])}  # groups containing a train-test copy edge
    lk_tv = np.array([x in g_tr or x in g_va for x in g])
    lk = np.array([x in g_tr for x in g])
    is_copy_tv = np.array([n in copy_tv for n in names])
    is_copy_tr = np.array([n in copy_tr for n in names])
    in2a = np.array([x in g_copy for x in g])
    S = {"full": np.ones(len(names), bool), "leaked_tv": lk_tv, "clean_tv": ~lk_tv, "copy_tv": is_copy_tv,
         "nocopy_tv": ~is_copy_tv, "leaked": lk, "clean": ~lk, "leaked_2a": lk & in2a, "leaked_2b": lk & ~in2a,
         "copy_in": lk & is_copy_tr, "nocopy_in": lk & ~is_copy_tr}
    assert not (is_copy_tr & ~lk).any(), "a copy-leaked image must sit in a leaked group"
    return names, g, {k: np.where(v)[0] for k, v in S.items()}


class Flat:
    """Per-image matches flattened once; a resample (image indices, repeats allowed) is gathered without Python
    loops. Equivalent to concatenating the per-image arrays in the order of the index."""

    def __init__(self, P):
        self.tp = np.concatenate([p[0].reshape(-1, 10) for p in P]).astype(bool)
        self.conf = np.concatenate([p[1] for p in P]); self.pcl = np.concatenate([p[2] for p in P])
        self.gcl = np.concatenate([p[3] for p in P]).astype(int)
        self.np_ = np.array([len(p[1]) for p in P]); self.ng = np.array([len(p[3]) for p in P])
        self.op = np.r_[0, np.cumsum(self.np_)[:-1]]; self.og = np.r_[0, np.cumsum(self.ng)[:-1]]
        self.C = np.stack([np.bincount(p[3].astype(int), minlength=12) for p in P])

    @staticmethod
    def gather(off, n, idx):
        c = n[idx]
        tot = int(c.sum())
        if tot == 0:
            return np.zeros(0, int)
        start = np.repeat(off[idx] - np.r_[0, np.cumsum(c)[:-1]], c)
        return start + np.arange(tot)


class Weighted:
    """mAP of a resample given as per-image multiplicities w (np.bincount of the drawn image indices). Predictions are
    sorted by confidence once per class; a multiplicity-k image contributes k times to the cumulative TP/FP counts
    and to the label count, which is what concatenating k copies does in ap_per_class (same 101-point COCO
    interpolation, ultralytics compute_ap). Checked against ap_per_class on the point estimates (see --check)."""

    def __init__(self, F):
        img_p = np.repeat(np.arange(len(F.np_)), F.np_)
        self.F, self.cls = F, {}
        for c in range(12):
            i = np.where(F.pcl == c)[0]
            o = i[np.argsort(-F.conf[i], kind="stable")]
            self.cls[c] = (img_p[o], F.tp[o].astype(float))

    def ap(self, w, c):
        from ultralytics.utils.metrics import compute_ap
        n_l = float((w * self.F.C[:, c]).sum())
        img, tp = self.cls[c]
        wp = w[img]
        m = wp > 0
        if not m.any() or n_l == 0:
            return np.zeros(10)
        wp, tp = wp[m][:, None].astype(float), tp[m]
        tpc, fpc = (tp * wp).cumsum(0), ((1 - tp) * wp).cumsum(0)
        rec, prec = tpc / (n_l + 1e-16), tpc / (tpc + fpc)
        return np.array([compute_ap(rec[:, j], prec[:, j])[0] for j in range(10)])

    def metric(self, idx, classes):
        w = np.bincount(idx, minlength=len(self.F.np_))
        ap = np.stack([self.ap(w, c) for c in classes])
        return float(ap[:, 0].mean()), float(ap.mean())


def load(model):
    z = np.load(CACHE / MODELS[model], allow_pickle=True)
    return Flat(list(z["per_image"])), json.loads(str(z["val"]))


def metric(F, idx, classes):
    from ultralytics.utils.metrics import ap_per_class
    ip, ig = Flat.gather(F.op, F.np_, idx), Flat.gather(F.og, F.ng, idx)
    r = ap_per_class(F.tp[ip], F.conf[ip], F.pcl[ip], F.gcl[ig])
    ap, cls = r[5], r[6]
    if classes is not None:
        ap = ap[np.isin(cls, list(classes))]
    return float(ap[:, 0].mean()), float(ap.mean())


def gtc(F, idx):
    return F.C[idx].sum(0)


def by_group(idx, g):
    d = {}
    for i in idx:
        d.setdefault(g[i], []).append(i)
    return [np.array(v) for v in d.values()]


def draw(rng, groups):
    pick = rng.integers(0, len(groups), len(groups))
    return np.concatenate([groups[k] for k in pick])


def ci(b):
    return [round(float(x), 4) for x in np.percentile(b, [2.5, 97.5])]


def run_task(task):
    """One (model, pair) unit: point estimates with ap_per_class, cluster-bootstrap draws with Weighted."""
    model, k = task
    a, b, nested = PAIRS[k]
    names, g, S = subsets()
    F, val = load(model)
    W = Weighted(F)
    rng = np.random.default_rng([SEED, list(MODELS).index(model), k])
    t0 = time.time()
    cl = [int(c) for c in np.where((gtc(F, S[a]) >= MIN_GT) & (gtc(F, S[b]) >= MIN_GT))[0]]
    pa, pb = metric(F, S[a], cl), metric(F, S[b], cl)
    ba, bb, red = [], [], 0
    if nested:
        pool = by_group(np.union1d(S[a], S[b]), g)
        ma = np.zeros(len(g), bool); ma[S[a]] = True
        while len(ba) < N_BOOT:
            s = draw(rng, pool)
            xa, xb = s[ma[s]], s[~ma[s]]
            if len(xa) == 0 or len(xb) == 0 or (gtc(F, xa)[cl] == 0).any() or (gtc(F, xb)[cl] == 0).any():
                red += 1
                continue
            ba.append(W.metric(xa, cl)); bb.append(W.metric(xb, cl))
    else:
        for sub, acc in ((S[a], ba), (S[b], bb)):
            grp = by_group(sub, g)
            while len(acc) < N_BOOT:
                s = draw(rng, grp)
                if (gtc(F, s)[cl] == 0).any():
                    red += 1
                    continue
                acc.append(W.metric(s, cl))
            if psutil.virtual_memory().available / 2**30 < 6:
                raise SystemExit("free RAM < 6 GB: stop")
    ba, bb = np.array(ba), np.array(bb)
    dd = ba - bb
    res = {"classes": cl, "nested": nested, "redrawn": red,
           a: {"mAP50": round(pa[0], 4), "mAP50_95": round(pa[1], 4), "ci95_mAP50": ci(ba[:, 0]), "ci95_mAP50_95": ci(ba[:, 1])},
           b: {"mAP50": round(pb[0], 4), "mAP50_95": round(pb[1], 4), "ci95_mAP50": ci(bb[:, 0]), "ci95_mAP50_95": ci(bb[:, 1])},
           "delta": {"mAP50": round(pa[0] - pb[0], 4), "mAP50_95": round(pa[1] - pb[1], 4),
                     "ci95_mAP50": ci(dd[:, 0]), "ci95_mAP50_95": ci(dd[:, 1])}}
    print(f"{model} {a} vs {b}: d50 {pa[0] - pb[0]:+.4f} {ci(dd[:, 0])} ({(time.time() - t0) / 60:.1f} min)", flush=True)
    return model, f"{a}_vs_{b}", res, val


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--paper")
    ap.add_argument("--workers", type=int, default=4)
    A = ap.parse_args()
    names, g, S = subsets()
    P0, _ = load("yolo26s_s0")  # Flat; gtc works on it
    R = {"protocol": __doc__.split("\n\n")[1].strip() + "\n\n" + __doc__.split("\n\n")[2].strip(),
         "n_boot": N_BOOT, "seed": SEED, "min_gt_per_class": MIN_GT,
         "subsets": {k: {"images": int(len(v)), "groups": int(len(set(g[v]))), "boxes": int(gtc(P0, v).sum())}
                     for k, v in S.items()}, "models": {}}
    print(json.dumps(R["subsets"]), flush=True)
    tasks = sorted(((m, k) for m in MODELS for k in range(len(PAIRS))), key=lambda t: "rtdetr" not in t[0])
    out = {}
    with mp.Pool(A.workers) as pool:
        for model, key, res, val in pool.imap_unordered(run_task, tasks):
            out.setdefault(model, {"ultralytics_val_full": val, "pairs": {}})["pairs"][key] = res
    for m in MODELS:
        F, _ = load(m)
        r = metric(F, S["full"], None)
        R["models"][m] = {"ultralytics_val_full": out[m]["ultralytics_val_full"],
                          "full": {"mAP50": round(r[0], 4), "mAP50_95": round(r[1], 4)},
                          "pairs": {f"{a}_vs_{b}": out[m]["pairs"][f"{a}_vs_{b}"] for a, b, _ in PAIRS}}
    Path(A.out).parent.mkdir(parents=True, exist_ok=True)
    Path(A.out).write_text(json.dumps(R, indent=1), encoding="utf-8")
    if A.paper:
        p = Path(A.paper) / "generated" / "numbers.json"
        J = json.loads(p.read_text(encoding="utf-8"))
        J["e2pp_cluster"] = R
        p.write_text(json.dumps(J, indent=1), encoding="utf-8")
    print("done", A.out)


if __name__ == "__main__":
    main()
