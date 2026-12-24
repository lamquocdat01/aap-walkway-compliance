"""Generate the T5 Kaggle notebooks: RF-DETR (DINOv2 backbone, NMS-free DETR) on PPE-Unified v1.1 and v1-fix, seeds 0
and 1, under the T4 protocol, for comparison with YOLO26s and RT-DETR-L (results/t4/).

What is held equal to T4 (kaggle/make_t4_notebooks.py):
  * data: the same input dataset ppe-unified-v1fix-v11 and the SAME preparation code (the DATA cell of T4 is
    imported, not copied): files copied to /kaggle/working, repeat-factor oversampling on train only (t 0.15, cap 4);
    RF-DETR >= 1.13 reads that Ultralytics YOLO folder directly (dataset_file="yolo"), so both detectors train on
    identical images and labels;
  * budget: 30 epochs, early stopping patience 10 on val mAP, checkpoint selected on val; test predicted once per run;
  * seeds 0 and 1; imgsz 640 (RF-DETR-S/M need a multiple of patch 16 x 2 windows = 32, so 640 is allowed as is).
What differs and is recorded in every row: optimizer/schedule are RF-DETR defaults (AdamW, lr 1e-4, lr_encoder
1.5e-4, EMA, multi-scale), batch 8 x grad-accum 2 (effective 16, as YOLO26s).

Every run writes COCO detection lists for val and test (results/preds/<key>_<split>.json, conf >= 0.001, <= 300 per
image) and scores them with pycocotools through scripts/rfdetr_vs_yolo_eval.py, so the local comparison
(scripts/rfdetr_vs_yolo_eval.py --pred ...) uses exactly these files. scripts/yolo2coco.py and
scripts/rfdetr_vs_yolo_eval.py are written into the notebook verbatim (one source of truth).

One notebook per (model, variant), so the two variants can run in parallel sessions; each resumes from its own
previous output (state.json + runs/<key>/last.ckpt). An optional last cell times RF-DETR and YOLO26s on the same T4.

Usage: python kaggle/make_t5_rfdetr_notebooks.py <out_dir> [--model rfdetr-s|rfdetr-m]
       (KAGGLE_USERNAME env fills kernel-metadata ids)
"""
import argparse
import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from make_t4_notebooks import DATA  # noqa: E402  (identical data preparation and RFS)

RFDETR_VERSION = "1.13.2"
LIB = {name: (HERE.parent / "scripts" / name).read_text(encoding="utf-8")
       for name in ("yolo2coco.py", "rfdetr_vs_yolo_eval.py")}

CONFIG = '''# ==================== CONFIG (T5: RF-DETR under the T4 protocol) ====================
MODEL      = "{model}"
VARIANTS   = {variants!r}
SEEDS      = [0, 1]
QUICK_TEST = False                # True: 2 epochs on 10% of the data, pipeline smoke test only
TIME_BUDGET_H = 11.5              # do not START a run that would end after this (previous run as estimate; limit 12 h)
RUN_LATENCY = True                # last cell: RF-DETR vs YOLO26s latency on this GPU
RFS_T, REPEAT_CAP = 0.15, 4       # E1 repeat-factor oversampling, train split only (same as T4)
HP = {{
    "rfdetr-s": dict(cls="RFDETRSmall",  resolution=640, epochs=30, batch_size=8, grad_accum_steps=2, lr=1e-4, patience=10),
    "rfdetr-m": dict(cls="RFDETRMedium", resolution=640, epochs=30, batch_size=4, grad_accum_steps=4, lr=1e-4, patience=10),
}}[MODEL]
PRED_BS = 8                       # images per predict() call

import os, glob, json, shutil, time, sys
T_START = time.time()
WORK = "/kaggle/working"; os.makedirs(f"{{WORK}}/results/preds", exist_ok=True)
STATE_PATH = f"{{WORK}}/state.json"
# resume: state.json + runs/ from THIS notebook's previous output, if it was added as input
for _st in glob.glob("/kaggle/input/**/state.json", recursive=True):
    try: _s = json.load(open(_st))
    except Exception: continue
    if any(k.startswith(f"t5_{{MODEL}}_{{v}}_") for k in _s for v in VARIANTS):
        shutil.copy(_st, STATE_PATH)
        _base = os.path.dirname(_st)
        for _d in ("runs", "results"):
            if os.path.isdir(f"{{_base}}/{{_d}}"): shutil.copytree(f"{{_base}}/{{_d}}", f"{{WORK}}/{{_d}}", dirs_exist_ok=True)
        print("CHECKPOINT LOADED FROM:", _st); break
STATE = json.load(open(STATE_PATH)) if os.path.exists(STATE_PATH) else {{}}
def save_state(): json.dump(STATE, open(STATE_PATH, "w"), indent=1, default=str)
def done(k): return k in STATE
def mark(k, v): STATE[k] = v; save_state()
print(f"[T5] {{MODEL}} {{VARIANTS}} | runs done:", [k for k in STATE] or "(none yet)")
'''

SETUP = f'''%pip install -q "rfdetr[train]=={RFDETR_VERSION}" ultralytics pycocotools
import torch
assert torch.cuda.is_available(), "Enable a GPU accelerator (T4 x2 or P100)!"
print("GPU:", torch.cuda.get_device_name(0))
'''

LIBCELL = ('# shared code, written verbatim from scripts/ of the repository\n'
           'os.makedirs(f"{WORK}/t5lib", exist_ok=True)\n'
           + "".join(f'open(f"{{WORK}}/t5lib/{n}", "w", encoding="utf-8").write({src!r})\n' for n, src in LIB.items())
           + 'sys.path.insert(0, f"{WORK}/t5lib")\n'
             'from yolo2coco import split_files, split_to_coco, yolo_names\n'
             'from rfdetr_vs_yolo_eval import coco_eval\n'
             'print("t5lib ready")\n')

TRAIN = '''import gc, random, numpy as np
import rfdetr
from importlib.metadata import version
from PIL import Image
Net = getattr(rfdetr, HP["cls"])
RFDETR_VER = version("rfdetr")
print("rfdetr", RFDETR_VER, "|", HP)

def predict_split(model, root, split):
    """COCO detection list for one split (image_id = sorted position, also keyed by file_name)."""
    files, dets = split_files(root, split), []
    for i in range(0, len(files), PRED_BS):
        chunk = files[i:i + PRED_BS]
        ims = [Image.open(p).convert("RGB") for p in chunk]
        res = model.predict(ims, threshold=0.001)
        res = res if isinstance(res, list) else [res]
        for j, (p, r) in enumerate(zip(chunk, res)):
            for (x0, y0, x1, y1), s, c in zip(r.xyxy, r.confidence, r.class_id):
                dets.append({"image_id": i + j, "file_name": p.name, "category_id": int(c),
                             "bbox": [float(x0), float(y0), float(x1 - x0), float(y1 - y0)], "score": float(s)})
    return dets

prev_h = 0.0
for variant in VARIANTS:
    root = None
    for sd in SEEDS:
        key = f"t5_{MODEL}_{variant}_s{sd}"
        if done(key): print("skip:", {k: v for k, v in STATE[key].items() if k != "ap50_test_per_class"}); continue
        if (time.time() - T_START) / 3600 + prev_h > TIME_BUDGET_H:
            print("time budget reached - stop; re-run this notebook with its output added as input to resume"); break
        root = root or os.path.dirname(prepare(variant))
        names = yolo_names(root)
        out = f"{WORK}/runs/{key}"; os.makedirs(out, exist_ok=True)
        random.seed(sd); np.random.seed(sd); torch.manual_seed(sd)
        kw = dict(dataset_dir=root, dataset_file="yolo", output_dir=out, seed=sd,
                  epochs=2 if QUICK_TEST else HP["epochs"], resolution=HP["resolution"],
                  batch_size=HP["batch_size"], grad_accum_steps=HP["grad_accum_steps"], lr=HP["lr"],
                  early_stopping=True, early_stopping_patience=HP["patience"],
                  run_test=False, tensorboard=False, progress_bar=None)
        last = f"{out}/last.ckpt"
        if os.path.exists(last):
            print("MID-RUN RESUME:", last); kw["resume"] = last
        t0 = time.time()
        m = Net()
        m.train(**kw)            # afterwards m holds checkpoint_best_total.pth (selected on val)
        train_min = round((time.time() - t0) / 60, 1)
        assert list(m.class_names) == names, f"class order {list(m.class_names)} != data.yaml {names}"
        row = {"model": MODEL, "variant": variant, "seed": sd, "epochs_cfg": HP["epochs"], "resolution": HP["resolution"],
               "batch_eff": HP["batch_size"] * HP["grad_accum_steps"], "lr": HP["lr"], "rfdetr": RFDETR_VER,
               "evaluator": "pycocotools maxDets 300", "train_min": train_min}
        for split in ("val", "test"):
            dets = predict_split(m, root, split)
            json.dump(dets, open(f"{WORK}/results/preds/{key}_{split}.json", "w"))
            ce = coco_eval(split_to_coco(root, split, names), dets, names)
            row[f"AP50_{split}"], row[f"AP50_95_{split}"] = round(ce["AP50"], 4), round(ce["AP50_95"], 4)
            if split == "test":
                row["ap50_test_per_class"] = {k: (None if v["AP50"] is None else round(v["AP50"], 4))
                                              for k, v in ce["per_class"].items()}
        mark(key, row); print({k: v for k, v in row.items() if k != "ap50_test_per_class"})
        prev_h = (time.time() - t0) / 3600
        # keep the selected weights and last.ckpt (resume); drop interval archives to stay under the output limit
        for f in glob.glob(f"{out}/*"):
            if os.path.basename(f) not in {"checkpoint_best_total.pth", "last.ckpt", "training_config.json"}:
                shutil.rmtree(f, ignore_errors=True) if os.path.isdir(f) else os.remove(f)
        del m; gc.collect(); torch.cuda.empty_cache()
'''

LATENCY = '''# RF-DETR vs YOLO26s latency on THIS GPU: batch 1, 640 px, end-to-end predict() (pre + model + post), median of
# 200 calls after 30 warm-up calls, on the same 50 test images. YOLO26s uses the COCO checkpoint yolo26s.pt (same
# architecture; an 80- vs 12-class head changes latency negligibly) with half=True; RF-DETR uses its own autocast.
if RUN_LATENCY:
    import numpy as np
    from ultralytics import YOLO
    done_keys = [k for k in STATE if k.startswith(f"t5_{MODEL}_")]
    best = next((f"{WORK}/runs/{k}/checkpoint_best_total.pth" for k in done_keys
                 if os.path.exists(f"{WORK}/runs/{k}/checkpoint_best_total.pth")), None)
    if best is None:
        print("no finished run with weights yet - skip latency")
    else:
        root = os.path.dirname(prepare(VARIANTS[0]))
        ims = [Image.open(p).convert("RGB") for p in split_files(root, "test")[:50]]
        def bench(fn, n=200, warm=30):
            for i in range(warm): fn(ims[i % len(ims)])
            torch.cuda.synchronize(); ts = []
            for i in range(n):
                t = time.perf_counter(); fn(ims[i % len(ims)]); torch.cuda.synchronize(); ts.append(time.perf_counter() - t)
            return round(float(np.median(ts)) * 1000, 2)
        rf = Net.from_checkpoint(best)
        def n_params(mod):
            try: return round(sum(p.numel() for p in mod.parameters()) / 1e6, 2)
            except Exception: return None
        y = YOLO("yolo26s.pt")
        lat = {"gpu": torch.cuda.get_device_name(0), "imgsz": 640, "batch": 1,
               MODEL: bench(lambda im: rf.predict(im, threshold=0.25)),
               "yolo26s": bench(lambda im: y.predict(im, imgsz=640, half=True, conf=0.25, verbose=False)),
               "params_M": {MODEL: n_params(getattr(rf.model, "model", rf.model)), "yolo26s": n_params(y.model)},
               "weights": best}
        print(lat); json.dump(lat, open(f"{WORK}/results/t5_{MODEL}_latency.json", "w"), indent=1)
        del rf, y; gc.collect(); torch.cuda.empty_cache()
'''

SUMMARY = '''import pandas as pd
rows = [v for k, v in STATE.items() if k.startswith(f"t5_{MODEL}_")]
df = pd.DataFrame(rows)
if len(df):
    df.drop(columns=["ap50_test_per_class"]).to_csv(f"{WORK}/results/t5_{MODEL}_runs.csv", index=False)
    pd.DataFrame([{"variant": r["variant"], "seed": r["seed"], **r["ap50_test_per_class"]} for r in rows]) \\
      .to_csv(f"{WORK}/results/t5_{MODEL}_ap50_per_class.csv", index=False)
    agg = df.groupby("variant")[["AP50_val", "AP50_test", "AP50_95_test"]].agg(["mean", "std", "count"]).round(4)
    display(agg); agg.to_csv(f"{WORK}/results/t5_{MODEL}_summary.csv")
# keep only results/, state.json and runs/ (weights needed to resume or to re-score); drop copied data and t5lib
for item in os.listdir(WORK):
    if item not in {"results", "state.json", "runs"}:
        p = os.path.join(WORK, item); shutil.rmtree(p, ignore_errors=True) if os.path.isdir(p) else os.remove(p)
print("output:", sorted(os.listdir(WORK)))
'''


def notebook(model, variants):
    title = (f"# T5 — RF-DETR ({model}) on PPE-Unified {' + '.join(variants)} × seeds 0,1\n"
             "T4 protocol (same data preparation and RFS, 30 ep, patience 10, 640 px). Add the dataset "
             "ppe-unified-v1fix-v11 as input; to resume, add this notebook's previous output as input and run all "
             "again. Scores are pycocotools; compare with YOLO26s locally via scripts/rfdetr_vs_yolo_eval.py.")
    cells = [("markdown", title), ("code", CONFIG.format(model=model, variants=variants)), ("code", SETUP),
             ("code", DATA), ("code", LIBCELL), ("code", TRAIN), ("code", LATENCY), ("code", SUMMARY)]
    return {"cells": [{"cell_type": t, "metadata": {}, "source": s.splitlines(keepends=True),
                       **({"outputs": [], "execution_count": None} if t == "code" else {})} for t, s in cells],
            "metadata": {"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"},
                         "language_info": {"name": "python"}},
            "nbformat": 4, "nbformat_minor": 5}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--model", default="rfdetr-s", choices=["rfdetr-s", "rfdetr-m"])
    a = ap.parse_args()
    out = Path(a.out)
    user = os.environ.get("KAGGLE_USERNAME", "<KAGGLE_USERNAME>")
    for variant, vslug in (("v1.1", "v11"), ("v1fix", "v1fix")):
        slug = f"t5-ppeu-{vslug}-{a.model}"
        d = out / slug
        d.mkdir(parents=True, exist_ok=True)
        (d / f"{slug}.ipynb").write_text(json.dumps(notebook(a.model, [variant]), indent=1), encoding="utf-8")
        (d / "kernel-metadata.json").write_text(json.dumps({
            "id": f"{user}/{slug}", "title": slug, "code_file": f"{slug}.ipynb", "language": "python",
            "kernel_type": "notebook", "is_private": True, "enable_gpu": True, "enable_internet": True,
            "dataset_sources": [f"{user}/ppe-unified-v1fix-v11"],
            "competition_sources": [], "kernel_sources": []}, indent=1), encoding="utf-8")
    print("written", out)


if __name__ == "__main__":
    main()
