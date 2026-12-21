"""Sinh 3 notebook Kaggle cho thí nghiệm Transformer vs YOLO (xem README.md cạnh file này).

  A  nb_a_ultra_lowdata : 2 lớp, 2.000 và 6.000 ảnh: YOLO26s f0/f5/f11, RT-DETR-L, YOLO26l f0 (Ultralytics)
  B  nb_b_rfdetr_lowdata: 2 lớp, 2.000 và 6.000 ảnh: RF-DETR-S (rfdetr)
  C  nb_c_yolo26l_full  : 12 lớp, toàn bộ train v1.1 + RFS: YOLO26l f0 (cùng cỡ với RF-DETR-S / RT-DETR-L)

Mọi model được chấm bằng CÙNG một bộ chấm pycocotools (maxDets 300) trên toàn bộ test v1.1.
Usage: python make_notebooks.py  -> ghi kaggle/<slug>/{<slug>.ipynb, kernel-metadata.json}
"""
import json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from repro_seed import SEED_CELL

USER = "haihoang1999"
DATASET = "quocdatlam/ppe-unified-v1fix-v11"

COMMON = r'''import os, sys, glob, json, shutil, time, random, gc
import yaml, numpy as np, pandas as pd
from pathlib import Path
from math import sqrt
QUICK_TEST = False          # True: 2 epoch, tập nhỏ, chỉ để thử pipeline
TRAIN_SEED = SEEDS["train"][0]
WORK = "/kaggle/working" if os.path.isdir("/kaggle/working") else os.path.abspath("work")
TMP = "/tmp/exp_data" if os.path.isdir("/kaggle/working") else os.path.join(WORK, "data")
os.makedirs(f"{WORK}/results", exist_ok=True)
STATE_PATH = f"{WORK}/state.json"
if not os.path.exists(STATE_PATH):      # resume: Add Input = output của lần chạy trước của chính notebook này
    for _st in glob.glob("/kaggle/input/**/state.json", recursive=True):
        try: _s = json.load(open(_st))
        except Exception: continue
        if any(k.startswith(NB_TAG) for k in _s):
            shutil.copy(_st, STATE_PATH)
            _r = os.path.join(os.path.dirname(_st), "runs")
            if os.path.isdir(_r): shutil.copytree(_r, f"{WORK}/runs", dirs_exist_ok=True)
            print("CHECKPOINT LOADED FROM:", _st); break
STATE = json.load(open(STATE_PATH)) if os.path.exists(STATE_PATH) else {}
def save_state(): json.dump(STATE, open(STATE_PATH, "w"), indent=1, default=str)
def mark(k, v): STATE[k] = v; save_state()
print(NB_TAG, "| runs done:", list(STATE) or "(none yet)")

def find_v11_root(base="/kaggle/input"):
    for y in glob.glob(f"{base}/**/data.yaml", recursive=True):
        root = os.path.dirname(y)
        if all(os.path.isdir(f"{root}/{s}/images") for s in ("train", "val", "test")) and \
           os.path.exists(f"{root}/manifest.csv") and "group_v11" in pd.read_csv(f"{root}/manifest.csv", nrows=1).columns:
            return root
    raise RuntimeError("Add Input dataset ppe-unified-v1fix-v11 (cần thư mục v1.1/)")

SRC = find_v11_root(os.environ.get("EXP_INPUT", "/kaggle/input"))
NAMES = yaml.safe_load(open(f"{SRC}/data.yaml"))["names"]
if isinstance(NAMES, dict): NAMES = [NAMES[k] for k in sorted(NAMES)]
ID = {n: i for i, n in enumerate(NAMES)}
TARGET = ["helmet", "no_helmet"]
def read_labels(split, stem):
    p = f"{SRC}/{split}/labels/{stem}.txt"
    return [l.split() for l in open(p) if l.strip()] if os.path.exists(p) else []
def images(split): return sorted(os.listdir(f"{SRC}/{split}/images"))
print("v1.1:", SRC, "|", NAMES)
repro_add("data", "dataset/manifest.csv", sha_file(f"{SRC}/manifest.csv"))
if os.path.exists(f"{SRC}/SHA256SUMS.csv"): repro_add("data", "dataset/SHA256SUMS.csv", sha_file(f"{SRC}/SHA256SUMS.csv"))
repro_add("seeds", "SEEDS", SEEDS)

def write_dataset(dst, files_by_split, keep_names, rfs=False):
    """Dataset YOLO tại dst: copy ảnh, ghi nhãn chỉ gồm keep_names (đánh số lại theo keep_names).
    rfs=True: repeat-factor sampling trên train như anh Đạt (t 0,15, cap 4)."""
    if os.path.exists(f"{dst}/data.yaml"): return f"{dst}/data.yaml"
    remap = {ID[n]: i for i, n in enumerate(keep_names)}
    presence = {}
    for sp, files in files_by_split.items():
        repro_add("data", f"{os.path.basename(dst)}/{sp}", {"n": len(files), "sha256": sha_list(files)})
        os.makedirs(f"{dst}/{sp}/images"); os.makedirs(f"{dst}/{sp}/labels")
        for fn in files:
            stem = Path(fn).stem; lab = read_labels(sp, stem)
            shutil.copy(f"{SRC}/{sp}/images/{fn}", f"{dst}/{sp}/images/{fn}")
            out = [" ".join([str(remap[int(r[0])])] + r[1:]) for r in lab if int(r[0]) in remap]
            open(f"{dst}/{sp}/labels/{stem}.txt", "w").write("\n".join(out) + ("\n" if out else ""))
            if sp == "train": presence[fn] = {int(o.split()[0]) for o in out}
    added = 0
    if rfs:
        n = len(presence); K = len(keep_names)
        f_c = {c: sum(c in s for s in presence.values()) / max(1, n) for c in range(K)}
        r_c = {c: max(1.0, sqrt(0.15 / max(f, 1e-6))) for c, f in f_c.items()}
        for fn, present in presence.items():
            if not present: continue
            r = min(4, max(r_c[c] for c in present))
            if r < 1.5: continue
            stem, ext = Path(fn).stem, Path(fn).suffix
            for k in range(int(round(r)) - 1):
                shutil.copy(f"{dst}/train/images/{fn}", f"{dst}/train/images/{stem}_rfs{k}{ext}")
                shutil.copy(f"{dst}/train/labels/{stem}.txt", f"{dst}/train/labels/{stem}_rfs{k}.txt"); added += 1
    with open(f"{dst}/data.yaml", "w") as f:
        f.write(f"path: {dst}\ntrain: train/images\nval: val/images\ntest: test/images\nnc: {len(keep_names)}\nnames:\n"
                + "".join(f"  {i}: {n}\n" for i, n in enumerate(keep_names)))
    print(f"dataset {dst}: " + ", ".join(f"{sp} {len(fs)}" for sp, fs in files_by_split.items()) + f" (+{added} RFS)")
    return f"{dst}/data.yaml"

def lowdata_files(n_train):
    """Tập con 2 lớp: train = n_train ảnh đầu của một hoán vị cố định (seed 0) các ảnh train có nhãn nón
    (nên 2.000 nằm trọn trong 6.000); val = 1.000 ảnh val có nhãn nón (cố định); test = toàn bộ test."""
    has = lambda sp, fn: any(NAMES[int(r[0])] in TARGET for r in read_labels(sp, Path(fn).stem))
    pool = [f for f in images("train") if has("train", f)]
    vpool = [f for f in images("val") if has("val", f)]
    test = images("test"); n_val = 1000
    if QUICK_TEST: n_train, n_val, test = min(n_train, 200), 100, sample_simple(test, 150, "quick_test")
    # cùng name -> cùng hoán vị: tập 2.000 nằm trọn trong tập 6.000
    return {"train": sample_simple(pool, n_train, "lowdata/train"), "val": sample_simple(vpool, n_val, "lowdata/val"),
            "test": sorted(test)}
'''

EVAL = r'''from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
from PIL import Image
import contextlib, io

def coco_gt(dst, names):
    """COCO ground truth (category_id = vị trí trong names + 1) từ nhãn YOLO của dst/test."""
    imgs, anns = [], []
    for i, fn in enumerate(sorted(os.listdir(f"{dst}/test/images"))):
        W, H = Image.open(f"{dst}/test/images/{fn}").size
        imgs.append({"id": i, "file_name": fn, "width": W, "height": H})
        for l in open(f"{dst}/test/labels/{Path(fn).stem}.txt"):
            if not l.strip(): continue
            c, cx, cy, w, h = l.split()[:5]; w, h = float(w) * W, float(h) * H
            anns.append({"id": len(anns) + 1, "image_id": i, "category_id": int(c) + 1, "iscrowd": 0, "area": w * h,
                         "bbox": [float(cx) * W - w / 2, float(cy) * H - h / 2, w, h]})
    return {"images": imgs, "annotations": anns, "categories": [{"id": k + 1, "name": n} for k, n in enumerate(names)]}

def coco_eval(gt, dets, names):
    """dets: list {image_id, category_id, bbox[x,y,w,h], score}. Trả mAP và AP từng lớp (IoU .50 và .50:.95)."""
    with contextlib.redirect_stdout(io.StringIO()):
        G = COCO(); G.dataset = gt; G.createIndex()
        D = G.loadRes(dets) if dets else None
    if D is None: return {"mAP50": 0.0, "mAP50_95": 0.0, "per_class": {}}
    E = COCOeval(G, D, "bbox"); E.params.maxDets = [1, 10, 300]
    with contextlib.redirect_stdout(io.StringIO()): E.evaluate(); E.accumulate()
    P = E.eval["precision"]            # [IoU, recall, class, area, maxDets]
    pc = {}
    for k, n in enumerate(names):
        p50, pall = P[0, :, k, 0, -1], P[:, :, k, 0, -1]
        pc[n] = {"ap50": round(float(p50[p50 > -1].mean()), 4) if (p50 > -1).any() else None,
                 "ap50_95": round(float(pall[pall > -1].mean()), 4) if (pall > -1).any() else None}
    # mAP = trung bình AP các lớp có GT (tính thẳng từ precision; summarize() hard-code maxDets=100 cho mAP50-95)
    m50 = [v["ap50"] for v in pc.values() if v["ap50"] is not None]
    m95 = [v["ap50_95"] for v in pc.values() if v["ap50_95"] is not None]
    return {"mAP50": round(float(np.mean(m50)), 4) if m50 else 0.0,
            "mAP50_95": round(float(np.mean(m95)), 4) if m95 else 0.0, "per_class": pc}

def dets_from(pred_fn, gt, names, chunk=16):
    """pred_fn(list đường dẫn) -> list (xyxy[N,4], score[N], class_name[N]) theo đúng thứ tự ảnh."""
    by_name = {n: k + 1 for k, n in enumerate(names)}
    files = [(im["id"], f"{TEST_DIR}/{im['file_name']}") for im in gt["images"]]
    out = []
    for s in range(0, len(files), chunk):
        part = files[s:s + chunk]
        for (iid, _), (xyxy, sc, cn) in zip(part, pred_fn([p for _, p in part])):
            for b, v, n in zip(xyxy, sc, cn):
                if n in by_name:
                    out.append({"image_id": iid, "category_id": by_name[n], "score": float(v),
                                "bbox": [float(b[0]), float(b[1]), float(b[2] - b[0]), float(b[3] - b[1])]})
    return out

def latency_ms(one_fn, paths, n=100):
    """Thời gian một lần gọi predict, batch 1, gồm tiền/hậu xử lý (PyTorch eager, GPU)."""
    import torch
    for p in paths[:10]: one_fn(p)
    torch.cuda.synchronize(); t = time.time()
    for p in paths[10:10 + n]: one_fn(p)
    torch.cuda.synchronize(); return round((time.time() - t) / max(1, len(paths[10:10 + n])) * 1000, 2)

def summarize_row(key, res, extra):
    pc = res["per_class"]
    row = {"key": key, **extra, "mAP50": res["mAP50"], "mAP50_95": res["mAP50_95"],
           **{f"{n}_ap50": (pc.get(n) or {}).get("ap50") for n in TARGET},
           **{f"{n}_ap50_95": (pc.get(n) or {}).get("ap50_95") for n in TARGET}, "per_class": pc, "quick_test": QUICK_TEST}
    if not QUICK_TEST and (row["helmet_ap50"] or 0) < 0.3:
        print("CẢNH BÁO: helmet AP50 < 0,3: kiểm tra ánh xạ lớp / toạ độ box trước khi tin số này")
    mark(key, row); print(json.dumps({k: v for k, v in row.items() if k != "per_class"}, indent=1, ensure_ascii=False))
'''

SETUP_ULTRA = '%pip install -q "ultralytics==8.4.249" pycocotools\nimport torch, ultralytics\nassert torch.cuda.is_available(), "Cần GPU"\nprint(torch.cuda.get_device_name(0), ultralytics.__version__, torch.__version__)\n'
SETUP_RFDETR = '%pip install -q "rfdetr[train]==1.13.2" pycocotools\nimport torch, rfdetr\nimport rfdetr.training  # báo lỗi ngay nếu thiếu thư viện train (bản 1 lỗi: thiếu faster_coco_eval)\nassert torch.cuda.is_available(), "Cần GPU"\nprint(torch.cuda.get_device_name(0), torch.__version__)\n'

ULTRA_TRAIN = r'''from ultralytics import YOLO, RTDETR
import torch

def ultra_pred(m):
    def f(paths):
        res = m.predict(paths, imgsz=640, conf=0.001, max_det=300, verbose=False)
        return [(r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy(), [r.names[int(c)] for c in r.boxes.cls.cpu().numpy()])
                for r in res]
    return f

def run_ultra(key, model, freeze, dyaml, names, extra):
    global TEST_DIR
    if key in STATE: print("skip", key); return
    hp = HP[model]; Net = RTDETR if model.startswith("rtdetr") else YOLO
    name = key; last = f"{WORK}/runs/{name}/weights/last.pt"; t0 = time.time()
    if os.path.exists(last):
        print("RESUME", last); m = Net(last); m.train(resume=True)
    else:
        batch = hp["batch"]
        while True:
            try:
                set_seed(TRAIN_SEED); m = Net(hp["weights"])
                if os.path.exists(hp["weights"]): repro_add("weights", hp["weights"], sha_file(hp["weights"]))
                m.train(data=dyaml, epochs=2 if QUICK_TEST else 30, imgsz=640, batch=batch, optimizer=hp["optimizer"],
                        lr0=hp["lr0"], patience=10, seed=TRAIN_SEED, deterministic=True, workers=WORKERS, freeze=freeze or None,
                        project=f"{WORK}/runs", name=name, exist_ok=True, plots=False, verbose=False)
                break
            except torch.cuda.OutOfMemoryError:
                batch //= 2; print("OOM -> batch", batch); gc.collect(); torch.cuda.empty_cache()
                shutil.rmtree(f"{WORK}/runs/{name}", ignore_errors=True)
                if batch < 4: raise
        extra = {**extra, "batch": batch}
    train_min = round((time.time() - t0) / 60, 1)
    best = f"{WORK}/runs/{name}/weights/best.pt"; m = Net(best if os.path.exists(best) else last)
    dst = os.path.dirname(dyaml); TEST_DIR = f"{dst}/test/images"
    gt = coco_gt(dst, names); res = coco_eval(gt, dets_from(ultra_pred(m), gt, names), names)
    paths = sorted(glob.glob(f"{TEST_DIR}/*"))
    lat = latency_ms(lambda p: m.predict(p, imgsz=640, conf=0.25, verbose=False), paths)
    params = round(sum(p.numel() for p in m.model.parameters()) / 1e6, 2)
    csv = f"{WORK}/runs/{name}/results.csv"
    epochs_run = len(pd.read_csv(csv)) if os.path.exists(csv) else None
    summarize_row(key, res, {**extra, "model": model, "freeze": freeze, "params_M": params, "latency_ms": lat,
                             "train_min": train_min, "epochs_run": epochs_run, "ultralytics": ultralytics.__version__,
                             "torch": torch.__version__, "gpu": torch.cuda.get_device_name(0)})
    if os.path.exists(last) and os.path.exists(best): os.remove(last)
    del m; gc.collect(); torch.cuda.empty_cache()
'''

A_CONFIG = 'NB_TAG = "A_"\n'
A_RUN = r'''HP = {"yolo26s": dict(weights="yolo26s.pt", batch=16, optimizer="auto", lr0=0.01),
      "yolo26l": dict(weights="yolo26l.pt", batch=16, optimizer="auto", lr0=0.01),
      "rtdetr-l": dict(weights="rtdetr-l.pt", batch=8, optimizer="AdamW", lr0=1e-4)}
SIZES = [2000, 6000]
ARMS = [("yolo26s", 0), ("yolo26s", 5), ("yolo26s", 11), ("rtdetr-l", 0), ("yolo26l", 0)]
for n in SIZES:
    dyaml = write_dataset(f"{TMP}/low_{n}", lowdata_files(n), TARGET)
    for model, fz in ARMS:
        run_ultra(f"A_{n}_{model}_f{fz}", model, fz, dyaml, TARGET, {"n_train": n, "classes": 2})

# Điểm "toàn bộ dữ liệu": chấm lại best.pt nhánh 2cls và 12cls của kernel helmet-2cls-vs-12cls (nếu đã Add Input)
for arm in ("2cls", "12cls"):
    key = f"A_full_yolo26s_f0_{arm}"
    bp = next(iter(glob.glob(f"/kaggle/input/**/runs/{arm}_s0/weights/best.pt", recursive=True)), None)
    if key in STATE or bp is None: continue
    dst = f"{TMP}/full_test_only"
    if not os.path.exists(f"{dst}/data.yaml"):
        write_dataset(dst, {"test": images("test")}, TARGET)
    TEST_DIR = f"{dst}/test/images"; m = YOLO(bp)
    gt = coco_gt(dst, TARGET); res = coco_eval(gt, dets_from(ultra_pred(m), gt, TARGET), TARGET)
    summarize_row(key, res, {"n_train": 12566, "classes": 2 if arm == "2cls" else 12, "model": "yolo26s", "freeze": 0,
                             "source": bp})
'''

B_CONFIG = 'NB_TAG = "B_"\n'
B_RUN = r'''from rfdetr import RFDETRSmall
import torch

def rf_pred(m):
    names = m.class_names
    def f(paths):
        d = m.predict(paths, threshold=0.001)
        d = d if isinstance(d, list) else [d]
        out = []
        for x in d:
            # bản 2 lỗi: ở ngưỡng 0.001 head có thể trả class_id ngoài class_names (slot thừa) -> IndexError.
            # Ưu tiên tên do rfdetr tự gán; id ngoài danh sách thì bỏ (tên rỗng -> dets_from bỏ qua) và đếm lại.
            cn = list(x.data["class_name"]) if "class_name" in x.data else [names[int(c)] if 0 <= int(c) < len(names) else "" for c in x.class_id]
            cn = [str(c) if c is not None else "" for c in cn]
            DROPPED["n"] += sum(1 for c in cn if c not in names); DROPPED["max_id"] = max([DROPPED["max_id"]] + [int(c) for c in x.class_id])
            out.append((x.xyxy, x.confidence, cn))
        return out
    return f
DROPPED = {"n": 0, "max_id": -1}

for n in [2000, 6000]:
    key = f"B_{n}_rfdetr-s_f0"
    if key in STATE: print("skip", key); continue
    dyaml = write_dataset(f"{TMP}/low_{n}", lowdata_files(n), TARGET); dst = os.path.dirname(dyaml)
    out = f"{WORK}/runs/{key}"; t0 = time.time()
    set_seed(TRAIN_SEED); m = RFDETRSmall()
    # giống bản RF-DETR-S của anh Dũng: batch 8 x grad_accum 2 = 16, lr 1e-4, 640 px, EMA, early stop patience 10
    m.train(dataset_dir=dst, epochs=2 if QUICK_TEST else 30, batch_size=8, grad_accum_steps=2, lr=1e-4,
            resolution=640, output_dir=out, early_stopping=True, early_stopping_patience=10, seed=TRAIN_SEED, num_workers=WORKERS,
            tensorboard=False, progress_bar=None)
    train_min = round((time.time() - t0) / 60, 1)
    best = next((f"{out}/{c}" for c in ("checkpoint_best_total.pth", "checkpoint_best_ema.pth") if os.path.exists(f"{out}/{c}")), None)
    m = RFDETRSmall.from_checkpoint(best) if best else m
    TEST_DIR = f"{dst}/test/images"
    print("class_names của model:", m.class_names)
    assert all(t in m.class_names for t in TARGET), f"model không có tên lớp {TARGET}: {m.class_names}"
    DROPPED.update(n=0, max_id=-1)
    gt = coco_gt(dst, TARGET); res = coco_eval(gt, dets_from(rf_pred(m), gt, TARGET), TARGET)
    print("box bị bỏ vì class_id ngoài danh sách:", DROPPED)
    paths = sorted(glob.glob(f"{TEST_DIR}/*"))
    lat = latency_ms(lambda p: m.predict(p, threshold=0.25), paths)
    params = round(sum(p.numel() for p in m.model.model.parameters()) / 1e6, 2)
    summarize_row(key, res, {"n_train": n, "classes": 2, "model": "rfdetr-s", "freeze": 0, "params_M": params,
                             "latency_ms": lat, "train_min": train_min, "checkpoint": best, "dropped_dets": DROPPED["n"], "max_class_id": DROPPED["max_id"], "rfdetr": __import__("importlib.metadata").metadata.version("rfdetr"),
                             "torch": torch.__version__, "gpu": torch.cuda.get_device_name(0)})
    for p in glob.glob(f"{out}/*.pth"):           # chỉ giữ checkpoint tốt nhất cho gọn output
        if p != best: os.remove(p)
    del m; gc.collect(); torch.cuda.empty_cache()
'''

C_CONFIG = 'NB_TAG = "C_"\n'
C_RUN = r'''HP = {"yolo26l": dict(weights="yolo26l.pt", batch=16, optimizer="auto", lr0=0.01)}
files = {sp: images(sp) for sp in ("train", "val", "test")}
if QUICK_TEST: files = {sp: sample_simple(f, max(50, len(f) // 10), f"quick_test/{sp}") for sp, f in files.items()}
dyaml = write_dataset(f"{TMP}/full12", files, NAMES, rfs=True)
run_ultra("C_full_yolo26l_f0_12cls", "yolo26l", 0, dyaml, NAMES, {"n_train": len(files["train"]), "classes": 12})
'''

SUMMARY = r'''repro_add("env", "env", env_info())
df = pd.DataFrame([{k: v for k, v in r.items() if k != "per_class"} for r in STATE.values()])
if len(df):
    df.to_csv(f"{WORK}/results/runs.csv", index=False); display(df)
    if df["quick_test"].astype(bool).any(): print("CÓ RUN QUICK_TEST: số liệu chỉ để thử pipeline, KHÔNG kết luận")
'''


def nb(title, config, setup, extra_cells):
    cells = [("markdown", title), ("code", config + SEED_CELL + COMMON), ("code", setup), ("code", EVAL)] + \
            [("code", c) for c in extra_cells] + [("code", SUMMARY)]
    return {"cells": [{"cell_type": t, "metadata": {}, "source": s.splitlines(keepends=True),
                       **({"outputs": [], "execution_count": None} if t == "code" else {})} for t, s in cells],
            "metadata": {"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"},
                         "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}


NOTEBOOKS = {
    "tvy-a-ultra-lowdata": (nb("# A: 2 lớp, 2.000 / 6.000 ảnh: YOLO26s f0/f5/f11, RT-DETR-L, YOLO26l", A_CONFIG, SETUP_ULTRA,
                               [ULTRA_TRAIN, A_RUN]), ["haihoang1999/helmet-2cls-vs-12cls"]),
    "tvy-b-rfdetr-lowdata": (nb("# B: 2 lớp, 2.000 / 6.000 ảnh: RF-DETR-S", B_CONFIG, SETUP_RFDETR, [B_RUN]), []),
    "tvy-c-yolo26l-full": (nb("# C: 12 lớp, toàn bộ v1.1: YOLO26l (cùng cỡ RF-DETR-S)", C_CONFIG, SETUP_ULTRA,
                              [ULTRA_TRAIN, C_RUN]), []),
}

if __name__ == "__main__":
    base = Path(__file__).with_name("kaggle")
    for slug, (book, kernels) in NOTEBOOKS.items():
        d = base / slug; d.mkdir(parents=True, exist_ok=True)
        (d / f"{slug}.ipynb").write_text(json.dumps(book, indent=1, ensure_ascii=False), encoding="utf-8")
        (d / "kernel-metadata.json").write_text(json.dumps({
            "id": f"{USER}/{slug}", "title": slug, "code_file": f"{slug}.ipynb", "language": "python",
            "kernel_type": "notebook", "is_private": True, "enable_gpu": True, "enable_internet": True,
            "dataset_sources": [DATASET], "competition_sources": [], "kernel_sources": kernels}, indent=1), encoding="utf-8")
    print("written", base)
