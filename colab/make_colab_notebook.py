"""Generate a Google Colab notebook that re-runs the PPE-Unified T4 experiment (v1-fix vs v1.1) for ONE detector.

Why a generator: the comparison is only fair if the new run uses exactly the data preparation, hyper-parameter
protocol and evaluator of the old run. So this file does not copy that code; it imports the DATA cell of
ppe/benchmark/kaggle/make_t4_notebooks.py (copy of the split + repeat-factor sampling, t 0.15, cap 4) and keeps the
T4 training/evaluation loop (Ultralytics train -> best.pt -> model.val on val and test). Only the platform parts
change for Colab:

  * input   : the Kaggle dataset ppe-unified-v1fix-v11 is downloaded to /content/input with the Kaggle API
              (token uploaded by run_colab.sh to /content/kaggle_api_token.txt, never written into the notebook);
  * output  : everything to fetch is written to /content/out, listed in /content/out/MANIFEST.txt;
  * resume  : a Colab VM is lost after `colab stop`, so run_colab.sh downloads state.json and the last.pt of an
              unfinished run, and uploads them again on the next attempt (/content/resume_state.json,
              /content/resume_<key>_last.pt; flat paths because `colab upload` does not create folders).

Models: presets "yolo26s" and "rtdetr-l" reproduce the old rows (E1/T4 hyper-parameters). Any other Ultralytics
detector (e.g. a newer transformer such as rtdetr-x.pt) is given with --family/--weights and the HP flags.

Usage:
  python colab/make_colab_notebook.py --tag c1_yolo26s --model yolo26s --variants v1.1 --seeds 0 [--quick]
  python colab/make_colab_notebook.py --tag c2_rtdetr-x --model rtdetr-x --family rtdetr --weights rtdetr-x.pt \\
         --batch 4 --optimizer AdamW --lr0 1e-4
Output: colab/notebooks/<tag>.ipynb (path inside the colab-cli container: /workspace/notebooks/<tag>.ipynb).
"""
import argparse
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
T4_DIR = HERE.parent / "ppe" / "benchmark" / "kaggle"
sys.path.insert(0, str(T4_DIR))
from make_t4_notebooks import DATA as T4_DATA  # noqa: E402  (identical data preparation and RFS)
from make_t5_rfdetr_notebooks import LIBCELL as T5_LIBCELL  # noqa: E402  (yolo2coco + pycocotools evaluator)
from make_t5_rfdetr_notebooks import RFDETR_VERSION  # noqa: E402

# Library versions pinned for every Colab run (the old Kaggle runs used whatever was current; recorded per row).
ULTRALYTICS_VERSION = "8.4.249"

# The T4 DATA cell searches /kaggle/input; on Colab the dataset is unpacked under INPUT (= /content/input).
_KAGGLE_GLOB = '"/kaggle/input/**/data.yaml"'
assert T4_DATA.count(_KAGGLE_GLOB) == 1, "make_t4_notebooks.DATA changed; update the Colab path patch"
DATA = T4_DATA.replace(_KAGGLE_GLOB, 'f"{INPUT}/**/data.yaml"')

# E1 hyper-parameters selected by HPO (ppe/benchmark/results/summary_0*.csv), as used in T4.
PRESETS = {
    "yolo26s": dict(family="yolo", weights="yolo26s.pt", epochs=30, imgsz=640, batch=16, optimizer="auto",
                    lr0=0.01, patience=10),
    "rtdetr-l": dict(family="rtdetr", weights="rtdetr-l.pt", epochs=30, imgsz=640, batch=8, optimizer="AdamW",
                     lr0=1e-4, patience=10),
    # T5 protocol (make_t5_rfdetr_notebooks.py): RF-DETR defaults, batch 8 x grad-accum 2 = effective 16
    "rfdetr-s": dict(family="rfdetr", weights="RFDETRSmall", epochs=30, imgsz=640, batch=8, grad_accum=2,
                     optimizer="AdamW", lr0=1e-4, patience=10),
}
DEFAULT_DATASET = "quocdatlam/ppe-unified-v1fix-v11"
# v1-fix test split as reported in ppe/results/PPE04_vs_PPE01_eval.md; checked so the data is the old data.
V1FIX_TEST = (1795, 5114)

CONFIG = '''# ==================== CONFIG (Colab re-run of T4: PPE-Unified v1-fix vs v1.1) ====================
RUN_TAG    = {tag!r}
MODEL      = {model!r}
FAMILY     = {family!r}            # "yolo" -> ultralytics.YOLO, "rtdetr" -> ultralytics.RTDETR
HP         = {hp!r}
VARIANTS   = {variants!r}
SEEDS      = {seeds!r}
QUICK_TEST = {quick!r}              # True: 2 epochs on 10% of the data, pipeline smoke test only
DATASET    = {dataset!r}
TIME_BUDGET_H = {budget!r}          # do not START a run that would end after this (previous run as estimate)
FETCH_WEIGHTS = {fetch_weights!r}   # list best.pt in MANIFEST.txt so run_colab.sh downloads it
RFS_T, REPEAT_CAP = (0.15 if HP.get("rfs", True) else 0.0), 4   # E1 repeat-factor oversampling, train only; t=0 -> off
V1FIX_TEST = {v1fix_test!r}         # (images, boxes) of the v1-fix test split of the old runs

import os, glob, json, shutil, time, sys
T_START = time.time()
INPUT, WORK, OUT = "/content/input", "/content/work", "/content/out"
for _d in (INPUT, WORK, OUT): os.makedirs(_d, exist_ok=True)
STATE_PATH = f"{{OUT}}/state.json"
# resume: state.json of a previous attempt, uploaded by run_colab.sh
if os.path.exists("/content/resume_state.json") and not os.path.exists(STATE_PATH):
    shutil.copy("/content/resume_state.json", STATE_PATH); print("STATE LOADED FROM previous attempt")
STATE = json.load(open(STATE_PATH)) if os.path.exists(STATE_PATH) else {{}}
def save_state(): json.dump(STATE, open(STATE_PATH, "w"), indent=1, default=str)
def done(k): return k in STATE
def mark(k, v): STATE[k] = v; save_state()
print(f"[{{RUN_TAG}}] {{MODEL}} | variants {{VARIANTS}} | seeds {{SEEDS}} | runs done:", list(STATE) or "(none yet)")
'''

SETUP = f'''import os, subprocess, sys
_pkgs = ["ultralytics=={ULTRALYTICS_VERSION}", "kaggle", "pycocotools"]
if FAMILY == "rfdetr": _pkgs.append("rfdetr[train]=={RFDETR_VERSION}")
subprocess.run([sys.executable, "-m", "pip", "install", "-q", *_pkgs], check=True)
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")   # deterministic cuBLAS
import torch
assert torch.cuda.is_available(), "No GPU: create the session with `colab new --gpu T4`"
GPU_NAME = torch.cuda.get_device_name(0)
print("GPU:", GPU_NAME)
'''

DOWNLOAD = '''# Kaggle dataset -> /content/input (token uploaded by run_colab.sh; never paste a token here)
import subprocess
if glob.glob(f"{INPUT}/**/data.yaml", recursive=True):
    print("dataset already present")
else:
    with open("/content/kaggle_api_token.txt") as f:
        os.environ["KAGGLE_API_TOKEN"] = f.read().strip()
    t0 = time.time()
    subprocess.run(["kaggle", "datasets", "download", "-d", DATASET, "-p", INPUT, "--unzip"], check=True)
    print(f"downloaded {DATASET} in {(time.time() - t0) / 60:.1f} min")
print(sorted(os.path.relpath(os.path.dirname(p), INPUT) for p in glob.glob(f"{INPUT}/**/data.yaml", recursive=True)))
'''

CHECK = '''# the data must be the data of the old runs: count images/boxes per split; v1-fix test must match the report
def split_counts(root, sp):
    boxes = 0
    for fn in os.listdir(f"{root}/{sp}/labels"):
        boxes += sum(1 for l in open(f"{root}/{sp}/labels/{fn}") if l.strip())
    return len(os.listdir(f"{root}/{sp}/images")), boxes
DATA_COUNTS = {v: {sp: split_counts(SRC[v], sp) for sp in ("train", "val", "test")} for v in VARIANTS}
for v, c in DATA_COUNTS.items(): print(v, c)
if "v1fix" in DATA_COUNTS:
    assert DATA_COUNTS["v1fix"]["test"] == tuple(V1FIX_TEST), \\
        f"v1fix test is {DATA_COUNTS['v1fix']['test']}, expected {tuple(V1FIX_TEST)}: not the dataset of the old runs"
'''

CLASSES = '''# optional class subset (HP["classes"]): only the LABELS change. prepare() has already chosen the RFS
# copies from the 12-class labels, so the training images are identical to the 12-class run; boxes of the other
# classes become background.
KEEP = HP.get("classes")
if KEEP:
    _prepare_all = prepare
    def prepare(variant):
        dyaml = _prepare_all(variant); root = os.path.dirname(dyaml)
        d = yaml.safe_load(open(dyaml)); names = [d["names"][k] for k in sorted(d["names"])]
        if names == KEEP: return dyaml
        new_id = {names.index(c): i for i, c in enumerate(KEEP)}
        for sp in ("train", "val", "test"):
            n_img = n_box = 0
            for lf in glob.glob(f"{root}/{sp}/labels/*.txt"):
                rows = [l.split() for l in open(lf) if l.strip()]
                kept = [[str(new_id[int(v[0])]), *v[1:]] for v in rows if int(v[0]) in new_id]
                with open(lf, "w") as f: f.write("".join(" ".join(v) + "\\n" for v in kept))
                n_img += bool(kept); n_box += len(kept)
            print(f"  {sp}: {n_box} boxes of {KEEP} in {n_img} images (of {len(os.listdir(f'{root}/{sp}/images'))})")
        d["names"] = dict(enumerate(KEEP))
        with open(dyaml, "w") as f: yaml.safe_dump(d, f, sort_keys=False)
        return dyaml
print("classes:", KEEP or "all 12")
'''

TRAIN = '''import gc, random, numpy as np, ultralytics
from ultralytics import YOLO, RTDETR
from PIL import Image
CURRENT = f"{OUT}/CURRENT_RUN.txt"     # tells run_colab.sh which checkpoint to rescue while training runs

def coco_row(dets, root, split, names):
    """pycocotools AP50 / AP50-95 / per-class AP50: the ONE evaluator of the merged table."""
    ce = coco_eval(split_to_coco(root, split, names), dets, names)
    return {f"coco_AP50_{split}": round(ce["AP50"], 4), f"coco_AP50_95_{split}": round(ce["AP50_95"], 4),
            **({"coco_ap50_test_per_class": {k: (None if v["AP50"] is None else round(v["AP50"], 4))
                                             for k, v in ce["per_class"].items()}} if split == "test" else {})}

def ul_predict(m, root, split):
    """Ultralytics predictions as a COCO list (conf 0.001, iou 0.7, max_det 300; same as rfdetr_vs_yolo_eval.py)."""
    # a list source is loaded as PIL images and r.path becomes "image<i>.jpg": keep the order ourselves
    files = split_files(root, split); dets = []
    for i0 in range(0, len(files), 16):
        chunk = files[i0:i0 + 16]
        for j, r in enumerate(m.predict(source=[str(p) for p in chunk], conf=0.001, iou=0.7, imgsz=HP["imgsz"],
                                        max_det=300, verbose=False)):
            dets += _ul_boxes(r, i0 + j, chunk[j].name)
    return dets

def _ul_boxes(r, image_id, name):
    out = []; b = r.boxes
    for (x0, y0, x1, y1), s, c in zip(b.xyxy.cpu().numpy(), b.conf.cpu().numpy(), b.cls.cpu().numpy()):
        out.append({"image_id": image_id, "file_name": name, "category_id": int(c),
                    "bbox": [float(x0), float(y0), float(x1 - x0), float(y1 - y0)], "score": float(s)})
    return out

def rf_predict(m, root, split, bs=8):
    files, dets = split_files(root, split), []
    for i in range(0, len(files), bs):
        chunk = files[i:i + bs]
        res = m.predict([Image.open(p).convert("RGB") for p in chunk], threshold=0.001)
        for j, (p, r) in enumerate(zip(chunk, res if isinstance(res, list) else [res])):
            for (x0, y0, x1, y1), s, c in zip(r.xyxy, r.confidence, r.class_id):
                dets.append({"image_id": i + j, "file_name": p.name, "category_id": int(c),
                             "bbox": [float(x0), float(y0), float(x1 - x0), float(y1 - y0)], "score": float(s)})
    return dets

def latency_ms(fn, ims, n=100, warm=20):
    for i in range(warm): fn(ims[i % len(ims)])
    torch.cuda.synchronize(); ts = []
    for i in range(n):
        t = time.perf_counter(); fn(ims[i % len(ims)]); torch.cuda.synchronize(); ts.append(time.perf_counter() - t)
    return round(float(np.median(ts)) * 1000, 2)

def finished_ckpt(path):
    """True when the Ultralytics training of this last.pt needs no more epochs: stripped at the end (epoch -1), last
    epoch reached, or early stopping already due (same rule as EarlyStopping: epoch - best_epoch >= patience). Then the
    rescued best.pt is evaluated directly instead of resuming, which would train one extra epoch."""
    try: ck = torch.load(path, map_location="cpu", weights_only=False)
    except Exception: return False
    if ck.get("epoch", 0) == -1: return True
    ep, st = ck.get("epoch", 0) + 1, ck.get("stopper") or {}
    return ep >= (2 if QUICK_TEST else HP["epochs"]) or \\
        (st.get("best_epoch") is not None and ep - st["best_epoch"] >= HP["patience"])

def join_uploaded():
    """run_colab.sh uploads files >= 95 MB as <name>.part000, .part001, ... + <name>.sha256 (the upload API rejects
    ~200 MB). Join them back and verify the sha256; a mismatch stops the run instead of resuming from a bad file."""
    import hashlib
    for sha in sorted(glob.glob("/content/*.sha256")):
        dst = sha[:-len(".sha256")]
        parts = sorted(glob.glob(dst + ".part[0-9][0-9][0-9]"))
        assert parts, f"{sha} without parts"
        h = hashlib.sha256()
        with open(dst, "wb") as o:
            for p in parts:
                b = open(p, "rb").read(); o.write(b); h.update(b)
        want = open(sha).read().strip()
        assert h.hexdigest() == want, f"{dst}: sha256 mismatch after joining {len(parts)} parts"
        for p in parts + [sha]: os.remove(p)
        print(f"joined {os.path.basename(dst)} from {len(parts)} parts (sha256 ok)")
join_uploaded()

def restore_rescued(key, run_dir):
    """Copy the checkpoint set rescued by run_colab.sh back into the run dir (same paths as on the lost VM).
    Uploaded as flat files /content/resume__<key>__<relative path with '/' written as '~'>."""
    got = []
    for p in sorted(glob.glob(f"/content/resume__{key}__*")):
        rel = os.path.basename(p)[len(f"resume__{key}__"):].replace("~", "/")
        dst = f"{run_dir}/{rel}"
        if not os.path.exists(dst):
            os.makedirs(os.path.dirname(dst), exist_ok=True); shutil.copy(p, dst); got.append(rel)
    if got: print("RESTORED from rescue:", got)

def announce(key, run_dir, progress, files):
    """Tell run_colab.sh what to rescue after each finished epoch (first file = resume checkpoint)."""
    open(CURRENT, "w").write("\\n".join([key, run_dir, progress, *files]) + "\\n")

prev_h = 0.0
for variant in VARIANTS:
    dyaml = None
    for sd in SEEDS:
        key = f"{RUN_TAG}_{variant}_s{sd}"
        if done(key): print("skip:", {k: v for k, v in STATE[key].items() if k != "ap50_test_per_class"}); continue
        if (time.time() - T_START) / 3600 + prev_h > TIME_BUDGET_H:
            print("time budget reached - stop; run run_colab.sh again to resume"); break
        dyaml = dyaml or prepare(variant)
        root = os.path.dirname(dyaml); names = yolo_names(root)
        run_dir = f"{WORK}/runs/{key}"; os.makedirs(run_dir, exist_ok=True)
        random.seed(sd); np.random.seed(sd); torch.manual_seed(sd)
        t0 = time.time()
        row = {"model": MODEL, "family": FAMILY, "variant": variant, "seed": sd, "epochs_cfg": HP["epochs"],
               "quick_test": QUICK_TEST, "freeze": HP.get("freeze", 0), "gpu": GPU_NAME, "platform": "colab",
               "ultralytics": ultralytics.__version__, "torch": torch.__version__, "hp": HP,
               "data_counts": DATA_COUNTS[variant]}
        ims = [Image.open(p).convert("RGB") for p in split_files(root, "test")[:50]]   # latency images
        if FAMILY == "rfdetr":
            # ---- RF-DETR (T5 protocol); it has no Ultralytics val, so pycocotools is its only evaluator ----
            import rfdetr
            from importlib.metadata import version
            last = f"{run_dir}/last.ckpt"; best = f"{run_dir}/checkpoint_best_total.pth"
            restore_rescued(key, run_dir)          # last.ckpt + best EMA/regular .pth: best-score tracking resumes
            uploaded = f"/content/resume_{key}_last.pt"   # rescue file of the previous runner version
            if os.path.exists(uploaded) and not os.path.exists(last): shutil.copy(uploaded, last)
            announce(key, run_dir, "metrics.csv", ["last.ckpt", "checkpoint_best_ema.pth",
                                                   "checkpoint_best_regular.pth", "last_ema.pth", "metrics.csv"])
            m = getattr(rfdetr, HP["weights"])()
            kw = dict(dataset_dir=root, dataset_file="yolo", output_dir=run_dir, seed=sd,
                      epochs=2 if QUICK_TEST else HP["epochs"], resolution=HP["imgsz"], batch_size=HP["batch"],
                      grad_accum_steps=HP.get("grad_accum", 1), lr=HP["lr0"], early_stopping=True,
                      early_stopping_patience=HP["patience"], run_test=False, tensorboard=False, progress_bar=None)
            if os.path.exists(last): print("MID-RUN RESUME:", last); kw["resume"] = last
            m.train(**kw)                       # afterwards m holds checkpoint_best_total.pth (selected on val)
            row["train_min"] = round((time.time() - t0) / 60, 1); row["rfdetr"] = version("rfdetr")
            assert list(m.class_names) == names, f"class order {list(m.class_names)} != data.yaml {names}"
            for split in ("val", "test"):
                dets = rf_predict(m, root, split)
                json.dump(dets, open(f"{OUT}/{key}_{split}_preds.json", "w"))
                row.update(coco_row(dets, root, split, names))
            row["latency_ms_b1"] = latency_ms(lambda im: m.predict(im, threshold=0.25), ims)
            try: row["params_M"] = round(sum(p.numel() for p in m.model.model.parameters()) / 1e6, 2)
            except Exception: row["params_M"] = None
            if FETCH_WEIGHTS and os.path.exists(best): shutil.copy(best, f"{OUT}/{key}_best.pth")
            for f in glob.glob(f"{run_dir}/*.csv") + glob.glob(f"{run_dir}/log*.txt"):
                shutil.copy(f, f"{OUT}/{key}_{os.path.basename(f)}")
            mark(key, row); os.remove(CURRENT)
            print({k: v for k, v in row.items() if not isinstance(v, dict)})
            prev_h = (time.time() - t0) / 3600
            del m; gc.collect(); torch.cuda.empty_cache()
            continue
        # ---- Ultralytics (YOLO26s / RT-DETR): Ultralytics val (= documented T4 numbers) AND pycocotools ----
        Net = RTDETR if FAMILY == "rtdetr" else YOLO
        last = f"{run_dir}/weights/last.pt"; best = f"{run_dir}/weights/best.pt"
        restore_rescued(key, run_dir)              # last.pt + best.pt + results.csv of the last synced epoch
        uploaded = f"/content/resume_{key}_last.pt"   # rescue file of the previous runner version
        if os.path.exists(uploaded) and not os.path.exists(last):
            os.makedirs(os.path.dirname(last), exist_ok=True); shutil.copy(uploaded, last)
        announce(key, run_dir, "results.csv", ["weights/last.pt", "weights/best.pt", "results.csv"])
        if os.path.exists(last) and not finished_ckpt(last):
            print("MID-RUN RESUME:", last); m = Net(last); m.train(resume=True)
            row["resumed"] = True
            row["trainable_frac"] = round(sum(p.numel() for p in m.trainer.model.parameters() if p.requires_grad)
                                          / sum(p.numel() for p in m.trainer.model.parameters()), 4)
        elif os.path.exists(last):
            print("TRAINING ALREADY COMPLETE in", last, "- evaluating the rescued best.pt"); row["resumed"] = True
        elif not os.path.exists(last):
            m = Net(HP["weights"])
            m.train(data=dyaml, epochs=2 if QUICK_TEST else HP["epochs"], imgsz=HP["imgsz"], batch=HP["batch"],
                    optimizer=HP["optimizer"], lr0=HP["lr0"], patience=HP["patience"], seed=sd, deterministic=True,
                    freeze=HP.get("freeze") or None,   # modules 0..N-1 frozen (YOLO26s: 11 backbone, 23 all but head)
                    **({"cls_pw": HP["cls_pw"]} if HP.get("cls_pw") else {}),   # inverse-frequency class weights
                    project=f"{WORK}/runs", name=key, exist_ok=True, plots=False, verbose=False)
            # trainable share as Ultralytics froze it (requires_grad of the live training model)
            row["trainable_frac"] = round(sum(p.numel() for p in m.trainer.model.parameters() if p.requires_grad)
                                          / sum(p.numel() for p in m.trainer.model.parameters()), 4)
        row["train_min"] = round((time.time() - t0) / 60, 1)
        m = Net(best if os.path.exists(best) else last)
        v = m.val(data=dyaml, split="val", verbose=False, project=f"{WORK}/val", name=f"{key}_val", exist_ok=True)
        t = m.val(data=dyaml, split="test", verbose=False, project=f"{WORK}/val", name=f"{key}_test", exist_ok=True)
        row.update({"mAP50_val": round(v.box.map50, 4), "mAP50_95_val": round(v.box.map, 4),
                    "mAP50_test": round(t.box.map50, 4), "mAP50_95_test": round(t.box.map, 4),
                    "P_test": round(t.box.mp, 4), "R_test": round(t.box.mr, 4),
                    "ap50_test_per_class": {t.names[int(c)]: round(float(a), 4)
                                            for c, a in zip(t.box.ap_class_index, t.box.ap50)},
                    "infer_ms_test": round(float(t.speed["inference"]), 2),
                    "params_M": round(sum(p.numel() for p in m.model.parameters()) / 1e6, 2)})
        for split in ("val", "test"):
            dets = ul_predict(m, root, split)
            json.dump(dets, open(f"{OUT}/{key}_{split}_preds.json", "w"))
            row.update(coco_row(dets, root, split, names))
        row["latency_ms_b1"] = latency_ms(lambda im: m.predict(im, imgsz=HP["imgsz"], half=True, conf=0.25,
                                                               verbose=False), ims)
        if os.path.exists(f"{run_dir}/results.csv"): shutil.copy(f"{run_dir}/results.csv", f"{OUT}/{key}_results.csv")
        if FETCH_WEIGHTS and os.path.exists(best): shutil.copy(best, f"{OUT}/{key}_best.pt")
        mark(key, row); os.remove(CURRENT)
        print({k: v for k, v in row.items() if not isinstance(v, dict)})
        prev_h = (time.time() - t0) / 3600
        del m; gc.collect(); torch.cuda.empty_cache()
'''

PLOTS = '''# Training history + evaluation charts (must appear as image/png in *_output.ipynb)
%matplotlib inline
import pandas as pd, matplotlib.pyplot as plt
keys = [k for k in STATE if k.startswith(f"{RUN_TAG}_")]
for key in keys:
    p = f"{OUT}/{key}_results.csv"
    if not os.path.exists(p): print("no results.csv for", key); continue
    h = pd.read_csv(p); h.columns = [c.strip() for c in h.columns]
    fig, ax = plt.subplots(1, 2, figsize=(12, 4))
    for c in [c for c in h.columns if "loss" in c]:
        ax[0].plot(h["epoch"], h[c], label=c)
    ax[0].set_title(f"{key}: losses"); ax[0].set_xlabel("epoch"); ax[0].legend(fontsize=7)
    for c in [c for c in h.columns if c.startswith("metrics/")]:
        ax[1].plot(h["epoch"], h[c], label=c.replace("metrics/", ""))
    ax[1].set_title(f"{key}: val metrics"); ax[1].set_xlabel("epoch"); ax[1].legend(fontsize=7)
    plt.tight_layout(); plt.show()
for key in keys:    # RF-DETR writes its own per-epoch csv (columns differ by release): plot every numeric column
    for p in sorted(glob.glob(f"{OUT}/{key}_*.csv")):
        if p.endswith("_results.csv"): continue
        h = pd.read_csv(p).select_dtypes("number")
        if len(h) < 2 or h.shape[1] < 2: continue
        h.plot(subplots=True, layout=(-1, 4), figsize=(14, 2.2 * ((h.shape[1] + 3) // 4)),
               title=f"{key}: {os.path.basename(p)}")
        plt.tight_layout(); plt.show()
if keys:   # pycocotools per-class AP50 on test: the evaluator shared by every row of the merged table
    pc = pd.DataFrame({k: STATE[k]["coco_ap50_test_per_class"] for k in keys if "coco_ap50_test_per_class" in STATE[k]})
    if len(pc.columns):
        pc.plot.bar(figsize=(12, 4), title=f"{MODEL}: test AP@50 per class (pycocotools)"); plt.ylim(0, 1)
        plt.tight_layout(); plt.show()
'''

SUMMARY = '''rows = [v for k, v in STATE.items() if k.startswith(f"{RUN_TAG}_")]
df = pd.DataFrame(rows)
if len(df):
    df.drop(columns=[c for c in df.columns if isinstance(df[c].iloc[0], dict)]) \\
      .to_csv(f"{OUT}/{RUN_TAG}_runs.csv", index=False)
    pd.DataFrame([{"variant": r["variant"], "seed": r["seed"], **r.get("coco_ap50_test_per_class", {})}
                  for r in rows]) \\
      .to_csv(f"{OUT}/{RUN_TAG}_ap50_per_class.csv", index=False)
    cols = [c for c in ("coco_AP50_test", "coco_AP50_95_test", "mAP50_test", "mAP50_95_test") if c in df]
    agg = df.groupby("variant")[cols].agg(["mean", "std", "count"]).round(4)
    display(agg); agg.to_csv(f"{OUT}/{RUN_TAG}_summary.csv")
files = sorted(f for f in os.listdir(OUT) if f not in {"MANIFEST.txt", "CURRENT_RUN.txt"}
               and (FETCH_WEIGHTS or not f.endswith((".pt", ".pth"))))
open(f"{OUT}/MANIFEST.txt", "w").write("".join(f + "\\n" for f in files))
print("to fetch:", files)
'''


def build(tag, model, hp, variants, seeds, quick, dataset, budget, fetch_weights):
    hp = dict(hp)
    family = hp.pop("family")
    title = (f"# {tag} — {model} on PPE-Unified {' + '.join(variants)} × seeds {', '.join(map(str, seeds))} (Colab)\n"
             "Re-run of the T4/T5 protocol (ppe/benchmark/kaggle/make_t4_notebooks.py, make_t5_rfdetr_notebooks.py): "
             "same data preparation and RFS. Every run is scored twice: Ultralytics val (the documented T4 numbers; "
             "not for RF-DETR) and pycocotools (the one evaluator of the merged table). Generated by "
             "colab/make_colab_notebook.py — edit the generator, not this file. Run it with colab/run_colab.sh.")
    cfg = CONFIG.format(tag=tag, model=model, family=family, hp=hp, variants=variants, seeds=seeds, quick=quick,
                        dataset=dataset, budget=budget, fetch_weights=fetch_weights, v1fix_test=list(V1FIX_TEST))
    cells = [("markdown", title), ("code", cfg), ("code", SETUP), ("code", DOWNLOAD), ("code", DATA),
             ("code", CHECK), ("code", T5_LIBCELL), ("code", CLASSES), ("code", TRAIN),
             ("code", PLOTS), ("code", SUMMARY)]
    return {"cells": [{"cell_type": t, "metadata": {}, "source": s.splitlines(keepends=True),
                       **({"outputs": [], "execution_count": None} if t == "code" else {})} for t, s in cells],
            "metadata": {"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"},
                         "language_info": {"name": "python"}, "accelerator": "GPU"},
            "nbformat": 4, "nbformat_minor": 5}


def resolve_hp(model, overrides):
    """Preset of the model (or of its family) with the given overrides; raises ValueError if incomplete."""
    hp = dict(PRESETS.get(model, {}))
    hp.update({k: v for k, v in overrides.items() if v is not None})
    if "family" not in hp or "weights" not in hp:
        raise ValueError(f"--model {model} is not a preset {sorted(PRESETS)}: give --family and --weights")
    base = PRESETS[{"rtdetr": "rtdetr-l", "rfdetr": "rfdetr-s"}.get(hp["family"], "yolo26s")]
    for k, v in base.items():
        hp.setdefault(k, v)  # protocol defaults of the same family (30 ep, 640 px, patience 10)
    return hp


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--tag", required=True, help="run id, e.g. c1_yolo26s (also the notebook file name)")
    ap.add_argument("--model", required=True, help="preset (yolo26s, rtdetr-l) or a free name with --family/--weights")
    ap.add_argument("--family", choices=["yolo", "rtdetr", "rfdetr"])
    ap.add_argument("--weights", help="Ultralytics weights to start from, e.g. rtdetr-x.pt")
    for k, typ in (("epochs", int), ("imgsz", int), ("batch", int), ("optimizer", str), ("lr0", float),
                   ("patience", int)):
        ap.add_argument(f"--{k}", type=typ)
    ap.add_argument("--freeze", type=int, help="freeze the first N modules (Ultralytics freeze=N; 0 = full fine-tune)")
    ap.add_argument("--no-rfs", dest="rfs", action="store_const", const=False, help="no repeat-factor sampling")
    ap.add_argument("--cls-pw", type=float, help="Ultralytics cls_pw: class weights (1/count)**cls_pw, in [0, 1]")
    ap.add_argument("--classes", nargs="+", help="train and score only these classes, e.g. helmet no_helmet")
    ap.add_argument("--variants", nargs="+", default=["v1.1"], choices=["v1.1", "v1fix"])
    ap.add_argument("--seeds", nargs="+", type=int, default=[0])
    ap.add_argument("--quick", action="store_true", help="smoke test: 2 epochs on 10%% of the data")
    ap.add_argument("--dataset", default=DEFAULT_DATASET, help="Kaggle slug of ppe-unified-v1fix-v11")
    ap.add_argument("--budget-h", type=float, default=11.0)
    ap.add_argument("--no-weights", action="store_true", help="do not download best.pt")
    ap.add_argument("--out", default=str(HERE / "notebooks"))
    a = ap.parse_args(argv)

    if not re.fullmatch(r"[A-Za-z0-9_.-]+", a.tag):
        ap.error("--tag may contain only letters, digits, '_', '-', '.'")
    try:
        hp = resolve_hp(a.model, {k: getattr(a, k) for k in
                                  ("family", "weights", "epochs", "imgsz", "batch", "optimizer", "lr0", "patience",
                                   "freeze", "rfs", "cls_pw", "classes")})
    except ValueError as e:
        ap.error(str(e))

    nb = build(a.tag, a.model, hp, a.variants, a.seeds, a.quick, a.dataset, a.budget_h, not a.no_weights)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"{a.tag}.ipynb"
    path.write_text(json.dumps(nb, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print("written", path)
    return path


if __name__ == "__main__":
    main()
