"""Sinh notebook Colab cho thí nghiệm: YOLO26s 2 lớp (helmet/no_helmet) vs 12 lớp trên PPE-Unified v1.1.

Câu hỏi: với bài toán nhà máy (chỉ cần nón bảo hộ), train model chỉ 2 lớp có phát hiện nón tốt hơn
model 12 lớp không? Xem README.md cạnh file này.

Dựa trên kaggle/make_t4_notebooks.py của anh Đạt (cùng siêu tham số, cùng RFS), thêm:
  - nhánh 2cls: giữ NGUYÊN ảnh train (kể cả bản sao RFS tính theo 12 lớp), chỉ bỏ nhãn không phải nón;
  - nhánh 12cls: chạy lại baseline trong CÙNG môi trường để so sánh không bị lệch phiên bản thư viện;
  - kiểm tra "ảnh nghi thiếu nhãn nón" theo nguồn trước khi train;
  - chạy trên Colab (lưu checkpoint vào Google Drive để resume) hoặc Kaggle.

Usage: python make_notebook.py   -> ghi helmet_2cls_colab.ipynb cạnh file này
"""
import json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from repro_seed import SEED_CELL

CONFIG = '''# ==================== CONFIG: YOLO26s 2 lớp vs 12 lớp (PPE-Unified v1.1) ====================
ARMS       = ["2cls", "12cls"]   # thêm "2cls_clean" để bỏ ảnh train/val nghi thiếu nhãn nón (xem cell kiểm tra)
SEEDS["train"] = [0]              # baseline anh Đạt có seed 0 và 1; thêm 1 nếu chênh lệch nằm trong vùng mơ hồ
QUICK_TEST = False                # True: 2 epoch trên 10% dữ liệu, chỉ để thử pipeline
RFS_T, REPEAT_CAP = 0.15, 4       # giống E1 / T4 của anh Đạt, chỉ áp lên train
RFS_FROM   = "12cls"              # "12cls": bản sao RFS tính theo 12 lớp, nên mọi nhánh train trên CÙNG tập ảnh
                                  # "2cls" : tính RFS theo nhãn của nhánh (với 2 lớp gần như không nhân bản ảnh nào)
HP = dict(weights="yolo26s.pt", epochs=30, imgsz=640, batch=16, optimizer="auto", lr0=0.01, patience=10)
# Nhánh "<arm>_musgd": cùng dữ liệu với <arm>, nhưng ép optimizer MuSGD (công thức train gốc của YOLO26).
# Lý do: optimizer="auto" chỉ chọn MuSGD khi ceil(số ảnh/64) × epoch > 10.000; với 30 epoch trên 12.566 ảnh
# (5.910 bước) nó chọn AdamW lr = 0,002×5/(4+số lớp) -> mọi run trước (của anh Đạt, anh Dũng, của mình) đều là AdamW.
OPT = {"2cls_musgd": dict(optimizer="MuSGD", lr0=0.01), "12cls_musgd": dict(optimizer="MuSGD", lr0=0.01)}
def data_arm(arm): return arm[:-len("_musgd")] if arm.endswith("_musgd") else arm
KAGGLE_DATASET = "quocdatlam/ppe-unified-v1fix-v11"   # DOI 10.34740/KAGGLE/DSV/21512695, dùng thư mục v1.1/
USE_DRIVE  = True                 # Colab: ghi runs/ và state.json vào Google Drive để resume khi bị ngắt
TARGET     = ["helmet", "no_helmet"]
HEAD_CLASSES = ["mask", "no_mask", "goggles", "no_goggles"]   # có box ở đầu người -> đầu đang hiện trong ảnh

import os, sys, glob, json, shutil, time
IN_COLAB  = "google.colab" in sys.modules
IN_KAGGLE = os.path.isdir("/kaggle/input")
if IN_COLAB and USE_DRIVE:
    from google.colab import drive
    drive.mount("/content/drive")
    WORK = "/content/drive/MyDrive/helmet_2cls"
elif IN_KAGGLE:
    WORK = "/kaggle/working"
else:
    WORK = os.path.abspath("helmet_2cls_work")
# dữ liệu để trên đĩa máy ảo, KHÔNG để trong /kaggle/working (giới hạn 20 GB và bị lưu thành output)
LOCAL = "/content/data" if IN_COLAB else "/tmp/helmet_2cls_data" if IN_KAGGLE else os.path.join(WORK, "data")
os.makedirs(f"{WORK}/results", exist_ok=True)
STATE_PATH = f"{WORK}/state.json"
if IN_KAGGLE and not os.path.exists(STATE_PATH):
    # resume trên Kaggle: Add Input = output của lần chạy trước của chính notebook này
    for _st in glob.glob("/kaggle/input/**/state.json", recursive=True):
        try: _s = json.load(open(_st))
        except Exception: continue
        if any(k.split("_s")[0] in ("2cls", "12cls", "2cls_clean", "2cls_musgd", "12cls_musgd") for k in _s):
            shutil.copy(_st, STATE_PATH)
            _runs = os.path.join(os.path.dirname(_st), "runs")
            if os.path.isdir(_runs): shutil.copytree(_runs, f"{WORK}/runs", dirs_exist_ok=True)
            print("CHECKPOINT LOADED FROM:", _st); break
STATE = json.load(open(STATE_PATH)) if os.path.exists(STATE_PATH) else {}
def save_state(): json.dump(STATE, open(STATE_PATH, "w"), indent=1, default=str)
def done(k): return k in STATE
def mark(k, v): STATE[k] = v; save_state()
print("WORK:", WORK, "| runs done:", list(STATE) or "(none yet)")
'''

SETUP = '''%pip install -q "ultralytics==8.4.249" kagglehub
import torch, ultralytics
assert torch.cuda.is_available(), "Bật GPU: Runtime > Change runtime type > T4 GPU"
print("GPU:", torch.cuda.get_device_name(0), "| ultralytics", ultralytics.__version__, "| torch", torch.__version__)
'''

DATA = '''import yaml, pandas as pd
from pathlib import Path
from collections import Counter, defaultdict
from math import sqrt

def find_v11_root():
    """Thư mục v1.1/ của dataset ppe-unified-v1fix-v11 (nhận theo nội dung: manifest có cột group_v11)."""
    yamls = glob.glob("/kaggle/input/**/data.yaml", recursive=True)
    if not yamls:
        if IN_COLAB:   # dataset public; nếu kagglehub đòi đăng nhập thì thêm KAGGLE_USERNAME, KAGGLE_KEY vào Colab Secrets
            from google.colab import userdata
            for k in ("KAGGLE_USERNAME", "KAGGLE_KEY"):
                try: os.environ[k] = userdata.get(k)
                except Exception: pass
        import kagglehub
        yamls = glob.glob(f"{kagglehub.dataset_download(KAGGLE_DATASET)}/**/data.yaml", recursive=True)
    for y in yamls:
        root = os.path.dirname(y)
        if not all(os.path.isdir(f"{root}/{s}/images") for s in ("train", "val", "test")): continue
        if os.path.exists(f"{root}/manifest.csv") and "group_v11" in pd.read_csv(f"{root}/manifest.csv", nrows=1).columns:
            return root
    raise RuntimeError("Không tìm thấy thư mục v1.1/ (data.yaml + manifest.csv có cột group_v11)")

SRC = find_v11_root()
NAMES = yaml.safe_load(open(f"{SRC}/data.yaml"))["names"]
if isinstance(NAMES, dict): NAMES = [NAMES[k] for k in sorted(NAMES)]
ID = {n: i for i, n in enumerate(NAMES)}
assert all(n in ID for n in TARGET + HEAD_CLASSES), NAMES
print("v1.1:", SRC, "|", len(NAMES), "lớp:", NAMES)

def read_labels(split, stem):
    p = f"{SRC}/{split}/labels/{stem}.txt"
    return [l.split() for l in open(p) if l.strip()] if os.path.exists(p) else []

def list_images(split):
    files = sorted(os.listdir(f"{SRC}/{split}/images"))
    if not QUICK_TEST: return files
    # mẫu ngẫu nhiên có seed: tên file gom theo nguồn, lấy 10% đầu sẽ chỉ ra ảnh của một nguồn
    return sample_simple(files, max(50, len(files) // 10), f"quick_test/{split}")

def is_suspect(rows):
    """Có box ở đầu người (mask/goggles...) nhưng không có box helmet/no_helmet: đầu hiện trong ảnh mà nón
    không được gán nhãn. Với model 2 lớp, cái nón trong ảnh đó bị học thành 'nền'."""
    cls = {NAMES[int(r[0])] for r in rows}
    return bool(cls & set(HEAD_CLASSES)) and not (cls & set(TARGET))

def source_of():
    """file stem -> nguồn (A/B/C), lấy từ manifest.csv; trả {} nếu không đọc được."""
    m = pd.read_csv(f"{SRC}/manifest.csv")
    col = next((c for c in m.columns if c.lower() == "source"), None)
    fcol = next((c for c in m.columns if c.lower() in ("file", "filename", "path")), None)
    if col is None or fcol is None: print("manifest không có cột source/file:", list(m.columns)); return {}
    return {Path(str(f)).stem: str(s) for f, s in zip(m[fcol], m[col])}
'''

CHECK = '''# Kiểm tra trước khi train: theo từng nguồn và split, bao nhiêu ảnh có nhãn nón, bao nhiêu ảnh "nghi thiếu nhãn nón".
SRC_OF = source_of()
rows = []
for sp in ("train", "val", "test"):
    stat = defaultdict(Counter)
    for fn in list_images(sp):
        stem = Path(fn).stem; lab = read_labels(sp, stem); s = SRC_OF.get(stem, "?")
        cls = {NAMES[int(r[0])] for r in lab}
        stat[s]["images"] += 1
        stat[s]["có helmet/no_helmet"] += bool(cls & set(TARGET))
        stat[s]["nghi thiếu nhãn nón"] += is_suspect(lab)
        stat[s]["box helmet"] += sum(NAMES[int(r[0])] == "helmet" for r in lab)
        stat[s]["box no_helmet"] += sum(NAMES[int(r[0])] == "no_helmet" for r in lab)
    for s, c in sorted(stat.items()): rows.append({"split": sp, "source": s, **c})
CHECK_DF = pd.DataFrame(rows).fillna(0)
display(CHECK_DF); CHECK_DF.to_csv(f"{WORK}/results/label_check.csv", index=False)
print("Nếu một nguồn có nhiều ảnh 'nghi thiếu nhãn nón', chạy thêm nhánh '2cls_clean' (bỏ các ảnh đó khỏi train/val;"
      " test giữ nguyên để mọi nhánh chấm trên cùng tập).")
'''

BUILD = '''def build(arm):
    """Tạo dữ liệu cho một nhánh trong LOCAL/<arm>. Ảnh được copy (không symlink, để Ultralytics tìm đúng file nhãn); nhãn được ghi lại.
    Test và val giữ nguyên ảnh ở mọi nhánh (2cls_clean chỉ bỏ ảnh nghi thiếu nhãn ở train và val)."""
    dst = f"{LOCAL}/{arm}"
    if os.path.exists(f"{dst}/data.yaml"): return f"{dst}/data.yaml"
    keep = list(range(len(NAMES))) if arm == "12cls" else [ID[n] for n in TARGET]
    remap = {old: new for new, old in enumerate(keep)}
    names = [NAMES[i] for i in keep]
    presence = {}   # stem -> các lớp có trong ảnh, dùng để tính RFS
    dropped = 0
    for sp in ("train", "val", "test"):
        os.makedirs(f"{dst}/{sp}/images"); os.makedirs(f"{dst}/{sp}/labels")
        for fn in list_images(sp):
            stem = Path(fn).stem; lab = read_labels(sp, stem)
            if arm == "2cls_clean" and sp != "test" and is_suspect(lab): dropped += 1; continue
            shutil.copy(f"{SRC}/{sp}/images/{fn}", f"{dst}/{sp}/images/{fn}")
            out = [" ".join([str(remap[int(r[0])])] + r[1:]) for r in lab if int(r[0]) in remap]
            open(f"{dst}/{sp}/labels/{stem}.txt", "w").write("\\n".join(out) + ("\\n" if out else ""))
            if sp == "train":
                presence[stem] = ({int(r[0]) for r in lab} if RFS_FROM == "12cls"
                                  else {keep[int(o.split()[0])] for o in out})
    # RFS trên train, đúng công thức của anh Đạt: r_c = max(1, sqrt(t / f_c)), r ảnh = min(cap, max r_c), nhân nếu r >= 1.5
    n = len(presence)
    classes = range(len(NAMES))
    f_c = {c: sum(1 for s in presence.values() if c in s) / max(1, n) for c in classes}
    r_c = {c: max(1.0, sqrt(RFS_T / max(f, 1e-6))) for c, f in f_c.items()}
    added = 0
    for stem, present in presence.items():
        if not present: continue
        r = min(REPEAT_CAP, max(r_c[c] for c in present))
        if r < 1.5: continue
        img = glob.glob(f"{dst}/train/images/{stem}.*")[0]
        for k in range(int(round(r)) - 1):
            ext = Path(img).suffix
            shutil.copy(img, f"{dst}/train/images/{stem}_rfs{k}{ext}")
            shutil.copy(f"{dst}/train/labels/{stem}.txt", f"{dst}/train/labels/{stem}_rfs{k}.txt")
            added += 1
    with open(f"{dst}/data.yaml", "w") as f:
        f.write(f"path: {dst}\\ntrain: train/images\\nval: val/images\\ntest: test/images\\nnames:\\n"
                + "".join(f"  {i}: {nm}\\n" for i, nm in enumerate(names)))
    print(f"{arm}: {len(names)} lớp | train {n} ảnh (+{added} bản sao RFS) | bỏ {dropped} ảnh nghi thiếu nhãn")
    return f"{dst}/data.yaml"
'''

TRAIN = '''from ultralytics import YOLO
import gc

def per_class(res):
    out = {}
    for i, c in enumerate(res.box.ap_class_index):
        n = res.names[int(c)]
        if n in TARGET:
            out[n] = {"ap50": round(float(res.box.ap50[i]), 4), "ap50_95": round(float(res.box.ap[i]), 4),
                      "P": round(float(res.box.p[i]), 4), "R": round(float(res.box.r[i]), 4)}
    return out

for arm in ARMS:
    for sd in SEEDS["train"]:
        key = f"{arm}_s{sd}"
        if done(key): print("skip:", key); continue
        dyaml = build(data_arm(arm))       # luôn dựng lại dữ liệu: resume cần đúng đường dẫn cũ; nhánh _musgd dùng chung dữ liệu
        opt = OPT.get(arm, dict(optimizer=HP["optimizer"], lr0=HP["lr0"]))
        last = f"{WORK}/runs/{key}/weights/last.pt"; t0 = time.time()
        if os.path.exists(last):
            print("RESUME:", last); m = YOLO(last); m.train(resume=True)
        else:
            set_seed(sd); m = YOLO(HP["weights"])
            m.train(data=dyaml, epochs=2 if QUICK_TEST else HP["epochs"], imgsz=HP["imgsz"], batch=HP["batch"],
                    optimizer=opt["optimizer"], lr0=opt["lr0"], patience=HP["patience"], seed=sd, deterministic=True, workers=WORKERS,
                    project=f"{WORK}/runs", name=key, exist_ok=True, plots=False, verbose=False)
        best = f"{WORK}/runs/{key}/weights/best.pt"
        m = YOLO(best if os.path.exists(best) else last)
        v = m.val(data=dyaml, split="val", verbose=False)
        t = m.val(data=dyaml, split="test", verbose=False)
        pc = per_class(t)
        row = {"arm": arm, "seed": sd, "quick_test": QUICK_TEST, "n_classes": len(t.names), "optimizer_arg": opt["optimizer"],
               "helmet_ap50": pc["helmet"]["ap50"], "no_helmet_ap50": pc["no_helmet"]["ap50"],
               "pair_ap50": round((pc["helmet"]["ap50"] + pc["no_helmet"]["ap50"]) / 2, 4),
               "pair_ap50_95": round((pc["helmet"]["ap50_95"] + pc["no_helmet"]["ap50_95"]) / 2, 4),
               "per_class_test": pc, "per_class_val": per_class(v),
               "mAP50_test_all": round(t.box.map50, 4), "mAP50_95_test_all": round(t.box.map, 4),
               "infer_ms": round(t.speed["inference"], 2), "train_min": round((time.time() - t0) / 60, 1),
               "ultralytics": ultralytics.__version__, "torch": torch.__version__, "gpu": torch.cuda.get_device_name(0)}
        mark(key, row); print(json.dumps(row, indent=1))
        del m; gc.collect(); torch.cuda.empty_cache()
'''

SUMMARY = '''# Baseline tham chiếu: YOLO26s 12 lớp của anh Đạt trên v1.1 (ppe/benchmark/results/t4/yolo26s/state.json, Ultralytics,
# KHÔNG rõ phiên bản thư viện). Nhánh 12cls trong notebook này là baseline chính vì cùng môi trường.
REF = {"Đạt 12cls s0": (0.8981, 0.9076), "Đạt 12cls s1": (0.8985, 0.9156)}
df = pd.DataFrame([{k: v for k, v in r.items() if not k.startswith("per_class")} for r in STATE.values()])
if len(df):
    df = df.sort_values(["arm", "seed"]); display(df); df.to_csv(f"{WORK}/results/runs.csv", index=False)
    g = df.groupby("arm")[["helmet_ap50", "no_helmet_ap50", "pair_ap50", "pair_ap50_95"]].mean().round(4)
    display(g)
    if df.get("quick_test", pd.Series([False])).fillna(False).astype(bool).any():
        print("CÓ RUN QUICK_TEST (2 epoch, 10% dữ liệu): số liệu chỉ để thử pipeline, KHÔNG kết luận."
              " Xoá state.json + runs/ rồi chạy lại với QUICK_TEST = False.")
    elif {"2cls", "12cls"} <= set(g.index):
        d = (g.loc["2cls"] - g.loc["12cls"]).round(4)
        print("Δ (2cls − 12cls), cùng môi trường:", d.to_dict())
        big = min(d["helmet_ap50"], d["no_helmet_ap50"])
        verdict = ("2 lớp tốt hơn rõ" if big >= 0.02 else
                   "12 lớp tốt hơn rõ" if max(d["helmet_ap50"], d["no_helmet_ap50"]) <= -0.02 else
                   "ngang nhau" if abs(d["pair_ap50"]) < 0.01 else "mơ hồ: chạy thêm seed 1")
        print("Kết luận theo luật đặt trước (README):", verdict)
    # MuSGD vs AdamW (optimizer=auto). Tham chiếu AdamW: kernel helmet-2cls-vs-12cls v1 (Kaggle T4, seed 0, cùng code/dữ liệu)
    REF_ADAMW = {"2cls": {"helmet_ap50": 0.9011, "no_helmet_ap50": 0.9104, "pair_ap50": 0.9058, "pair_ap50_95": 0.4624}}
    for a in [x for x in g.index if x.endswith("_musgd")]:
        base = data_arm(a)
        ref = g.loc[base].to_dict() if base in g.index else REF_ADAMW.get(base)
        if ref is None: continue
        d = {k: round(float(g.loc[a][k]) - ref[k], 4) for k in ref}
        print(f"Δ ({a} − {base} AdamW):", d, "| 1 seed: |Δ| < 0,01 coi như ngang (nhiễu seed ~0,003–0,01)")
    print("Tham chiếu anh Đạt (helmet, no_helmet):", REF)
# Colab: kết quả đã nằm trong Google Drive / helmet_2cls (state.json, results/, runs/*/weights/best.pt)
# Kaggle: kết quả nằm trong Output của notebook (state.json, results/, runs/). Chỉ giữ best.pt/last.pt cho gọn output.
if IN_KAGGLE:
    for f in glob.glob(f"{WORK}/runs/*/weights/epoch*.pt"): os.remove(f)
'''


def notebook():
    cells = [
        ("markdown", "# YOLO26s: 2 lớp (helmet/no_helmet) vs 12 lớp trên PPE-Unified v1.1\n"
                     "Câu hỏi: nhà máy chỉ cần nón bảo hộ (hành vi 1 và 5). Train model chỉ 2 lớp có bắt nón tốt hơn model 12 lớp không?\n\n"
                     "Cách chạy (Colab): Runtime > T4 GPU, rồi Run all. Bị ngắt giữa chừng thì Run all lại, notebook tự resume từ Google Drive.\n\n"
                     "Cách chạy (Kaggle): Add Input dataset `quocdatlam/ppe-unified-v1fix-v11`; Settings: Accelerator GPU T4, Internet ON "
                     "(cần tài khoản đã xác minh số điện thoại); Save Version > Save & Run All. Resume: Add Input output của lần chạy trước.\n\n"
                     "Chi phí ước tính: khoảng 2 h GPU T4 mỗi run (2 nhánh × 1 seed ≈ 4–5 h). Chi tiết: README.md."),
        ("code", SEED_CELL + CONFIG), ("code", SETUP), ("code", DATA),
        ("markdown", "## Kiểm tra nhãn nón theo nguồn (đọc kỹ trước khi train)"), ("code", CHECK),
        ("code", BUILD), ("markdown", "## Train và đánh giá"), ("code", TRAIN),
        ("markdown", "## Tổng hợp"), ("code", SUMMARY),
    ]
    return {"cells": [{"cell_type": t, "metadata": {}, "source": s.splitlines(keepends=True),
                       **({"outputs": [], "execution_count": None} if t == "code" else {})} for t, s in cells],
            "metadata": {"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"},
                         "language_info": {"name": "python"}, "accelerator": "GPU",
                         "colab": {"gpuType": "T4", "provenance": []}},
            "nbformat": 4, "nbformat_minor": 5}


if __name__ == "__main__":
    here = Path(__file__).parent
    out = here / "helmet_2cls_colab.ipynb"
    out.write_text(json.dumps(notebook(), indent=1, ensure_ascii=False), encoding="utf-8")
    print("written", out)
    # Kernel Kaggle riêng cho nhánh MuSGD (2cls), so với kết quả AdamW của kernel helmet-2cls-vs-12cls
    k = here / "kaggle_kernel_musgd"; k.mkdir(exist_ok=True)
    nb = notebook()
    src = "".join(nb["cells"][1]["source"]).replace('ARMS       = ["2cls", "12cls"]', 'ARMS       = ["2cls_musgd"]')
    assert 'ARMS       = ["2cls_musgd"]' in src
    nb["cells"][1]["source"] = src.splitlines(keepends=True)
    (k / "helmet-2cls-musgd.ipynb").write_text(json.dumps(nb, indent=1, ensure_ascii=False), encoding="utf-8")
    (k / "kernel-metadata.json").write_text(json.dumps({
        "id": "haihoang1999/helmet-2cls-musgd", "title": "helmet-2cls-musgd", "code_file": "helmet-2cls-musgd.ipynb",
        "language": "python", "kernel_type": "notebook", "is_private": True, "enable_gpu": True, "enable_internet": True,
        "dataset_sources": ["quocdatlam/ppe-unified-v1fix-v11"], "competition_sources": [], "kernel_sources": []}, indent=1))
    print("written", k)
