"""Sinh notebook Colab chạy lại bảng T4 YOLO26s của anh Đạt (v1fix vs v1.1, seed 0 và 1) bằng CHÍNH code của anh ấy.

Notebook = các cell gốc từ ppe/benchmark/kaggle/make_t4_notebooks.py (không sửa logic train/đánh giá), cộng:
  - cell 0 (Colab wrapper): mount Drive, tải dataset Kaggle về /kaggle/input/ (đúng chỗ code gốc tìm), kiểm SHA256,
    đặt seed toàn cục + CUBLAS_WORKSPACE_CONFIG, lấy state.json (các run đã xong) từ Drive, và chạy luồng nền sao lưu state.json + last.pt/best.pt lên Drive mỗi 5 phút (Colab hay bị ngắt);
  - cell RESUME ngay trước cell train: khôi phục run train dở (last.pt) từ Drive, kể cả khi chưa có state.json;
  - mọi đường dẫn /kaggle/... đổi thành /content/kaggle/... (Colab có /kaggle/input chỉ đọc);
  - SETUP: ghim ultralytics==8.4.249 (bản gốc `%pip install -q ultralytics` không ghim phiên bản, log của anh ấy trong repo
    rỗng nên không biết đã dùng bản nào). Đây là thay đổi DUY NHẤT trong cell gốc;
  - cell cuối: so từng run với state.json của anh ấy (nhúng sẵn lúc sinh notebook) theo ngưỡng đặt trước, ghi
    results/verify_report.json và results/repro.json.

Usage: python make_colab.py   -> verify_dat_t4_colab.ipynb cạnh file này
"""
import json, sys, importlib.util
from pathlib import Path

HERE = Path(__file__).resolve().parent
# repo anh Đạt: MBA/aap-walkway-compliance (bản làm việc) hoặc gốc repo (khi file này nằm trong haimodel/experiments/)
CANDIDATES = [HERE.parents[1] / "aap-walkway-compliance", HERE.parents[2]]
REPO = next(p for p in CANDIDATES if (p / "ppe/benchmark/kaggle/make_t4_notebooks.py").exists())
spec = importlib.util.spec_from_file_location("t4", REPO / "ppe/benchmark/kaggle/make_t4_notebooks.py")
T4 = importlib.util.module_from_spec(spec); spec.loader.exec_module(T4)
REF = json.load(open(REPO / "ppe/benchmark/results/t4/yolo26s/state.json", encoding="utf-8"))
REF = {k: {m: v[m] for m in ("mAP50_val", "mAP50_95_val", "mAP50_test", "mAP50_95_test")} |
          {"helmet_ap50": v["ap50_test_per_class"]["helmet"], "no_helmet_ap50": v["ap50_test_per_class"]["no_helmet"]}
       for k, v in REF.items()}
PIN = "ultralytics==8.4.249"
KROOT = "/content/kaggle"   # thay cho /kaggle (chỉ đọc trên Colab)
DATASET = "quocdatlam/ppe-unified-v1fix-v11"

WRAPPER = f'''# ==================== COLAB WRAPPER (không thuộc code gốc của anh Đạt) ====================
# Runtime > Change runtime type > T4 GPU. Không cần tài khoản Kaggle (dataset công khai, tải ẩn danh).
# Bị ngắt giữa chừng: Run all lại, notebook tự resume từ Google Drive.
SEED_GLOBAL = 0                      # seed toàn cục cho random/numpy/torch trước khi chạy; mỗi run còn seed=0/1 riêng (code gốc)
DRIVE_DIR = "/content/drive/MyDrive/verify_dat_t4"
DATASET = "{DATASET}"

import os, sys, glob, json, shutil, time, hashlib, threading, subprocess, random, zipfile
assert "google.colab" in sys.modules, "Notebook này dành cho Colab"
os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"   # cuBLAS tất định (cần trước khi CUDA khởi tạo)
from google.colab import drive
drive.mount("/content/drive"); os.makedirs(DRIVE_DIR, exist_ok=True)

import numpy as np, torch
random.seed(SEED_GLOBAL); np.random.seed(SEED_GLOBAL); torch.manual_seed(SEED_GLOBAL); torch.cuda.manual_seed_all(SEED_GLOBAL)
torch.backends.cudnn.deterministic = True; torch.backends.cudnn.benchmark = False

# 1) dataset vào đúng chỗ code gốc tìm: /kaggle/input/**/data.yaml
DS = "/kaggle/input/ppe-unified-v1fix-v11"
# Lần chạy 2 (22/12): DS thành SYMLINK (cache kagglehub là symlink) -> glob("input/**") của code gốc không đi vào symlink,
# báo "dataset inputs: {{}}". Luôn đặt thư mục THẬT tại DS.
if os.path.islink(DS):
    _real = os.path.realpath(DS); os.unlink(DS); shutil.move(_real, DS); print("đã thay symlink bằng thư mục thật:", _real)
if not glob.glob(f"{{DS}}/**/data.yaml", recursive=True):
    # dataset công khai: tải ẩn danh, KHÔNG cần tài khoản/key Kaggle. Ghim version 3 (bản anh Đạt dùng; SHA256 kiểm ở bước 2)
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "kagglehub"], check=True)
    import kagglehub
    p = kagglehub.dataset_download(f"{{DATASET}}/versions/3")
    os.makedirs(os.path.dirname(DS), exist_ok=True)
    shutil.move(os.path.realpath(p), DS)   # realpath: chuyển thư mục thật, không chuyển symlink
assert not os.path.islink(DS) and os.path.isdir(DS)
_found = [os.path.dirname(y) for y in glob.glob(os.path.dirname(DS) + "/**/data.yaml", recursive=True)]
print("data.yaml thấy từ input/** (cách code gốc tìm):", _found)
assert len(_found) >= 2, "code gốc sẽ không thấy dataset"
print("dataset:", sorted(os.listdir(DS)))

# 2) kiểm tra dữ liệu đúng bản anh Đạt công bố: SHA256 các file mà SHA256SUMS.txt liệt kê
def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""): h.update(b)
    return h.hexdigest()
import csv
TOP = os.path.dirname(glob.glob(f"{{DS}}/**/SHA256SUMS.txt", recursive=True)[0])   # gốc dataset
SUMS = {{}}
for line in open(f"{{TOP}}/SHA256SUMS.txt"):              # tầng 1: README, ERRATA, SHA256SUMS.csv của từng bộ
    if line.strip():
        d, fn = line.split()[0], line.split()[-1].lstrip("*")
        p = os.path.join(TOP, fn); SUMS[fn] = os.path.isfile(p) and sha(p) == d
        print("SHA256", "OK " if SUMS[fn] else "SAI", fn)
for v in ("v1fix", "v1.1"):                                 # tầng 2: MỌI file (ảnh, nhãn, manifest) của từng bộ
    rows_ = list(csv.DictReader(open(f"{{TOP}}/{{v}}/SHA256SUMS.csv")))
    bad = [r["path"] for r in rows_ if not os.path.isfile(f"{{TOP}}/{{v}}/{{r['path']}}") or sha(f"{{TOP}}/{{v}}/{{r['path']}}") != r["sha256"]]
    SUMS[f"{{v}}/* ({{len(rows_)}} file)"] = not bad
    print(f"SHA256 {{v}}: {{len(rows_) - len(bad)}}/{{len(rows_)}} file khớp", ("| sai: " + str(bad[:5])) if bad else "")
assert all(SUMS.values()), "Dữ liệu khác bản công bố: dừng lại, không so sánh được"

# 3) resume, phần 1: các run ĐÃ XONG (state.json). Run train dở được khôi phục ở cell "RESUME" trước cell train.
os.makedirs("/kaggle/working", exist_ok=True)
if os.path.exists(f"{{DRIVE_DIR}}/state.json") and not os.path.exists("/kaggle/working/state.json"):
    shutil.copy(f"{{DRIVE_DIR}}/state.json", "/kaggle/working/state.json")
    print("run đã xong (từ Drive):", list(json.load(open("/kaggle/working/state.json"))))

# 4) sao lưu nền lên Drive mỗi 5 phút (chỉ state, kết quả, last.pt/best.pt, csv; không sao lưu ảnh)
def backup():
    W = "/kaggle/working"
    for p in ([f"{{W}}/state.json"] + glob.glob(f"{{W}}/results/*") + glob.glob(f"{{W}}/runs/*/weights/last.pt")
              + glob.glob(f"{{W}}/runs/*/weights/best.pt") + glob.glob(f"{{W}}/runs/*/*.csv") + glob.glob(f"{{W}}/runs/*/args.yaml")):
        if os.path.isfile(p):
            q = f"{{DRIVE_DIR}}/{{os.path.relpath(p, W)}}"; os.makedirs(os.path.dirname(q), exist_ok=True)
            try:      # ghi file tạm rồi đổi tên: bị ngắt giữa chừng không làm hỏng bản cũ trên Drive
                shutil.copy(p, q + ".tmp")
                if p.endswith(".pt") and not zipfile.is_zipfile(q + ".tmp"): continue   # đang được ghi dở: để lượt sau
                os.replace(q + ".tmp", q)
            except Exception as e: print("backup lỗi:", e)
def _loop():
    while True: time.sleep(300); backup()
threading.Thread(target=_loop, daemon=True).start()
print("Drive backup mỗi 5 phút ->", DRIVE_DIR)
'''

RESUME = '''# ==================== RESUME run train dở từ Drive (không thuộc code gốc) ====================
# state.json chỉ có khi xong TRỌN một run, nên run dở phải khôi phục riêng từ runs/<run>/weights/last.pt trên Drive.
# (Lỗi 22/12: thiếu bước này nên bị ngắt trước khi xong run đầu là train lại từ đầu.) Chạy sau cell cài ultralytics.
def restore_unfinished():
    for last in sorted(glob.glob(f"{DRIVE_DIR}/runs/*/weights/last.pt")):
        src = os.path.dirname(os.path.dirname(last)); name = os.path.basename(src); dst = f"{WORK}/runs/{name}"
        if done(name): continue
        if os.path.exists(f"{dst}/weights/last.pt"): print("giữ bản trên máy (mới hơn Drive):", name); continue
        try:
            ck = torch.load(last, map_location="cpu", weights_only=False); ep = ck["epoch"]; targs = ck["train_args"]
        except Exception as e:
            ck, ep, why = None, -1, f"không đọc được ({e})"
        else: why = "đã train xong nhưng chưa chấm, ultralytics không resume được"
        if ep < 0:      # giữ lại bản này, vì backup sẽ ghi đè last.pt khi run train lại
            keep = f"{os.path.dirname(last)}/last_{time.strftime('%Y%m%d_%H%M%S')}.pt"; shutil.copy(last, keep)
            print(f"CẢNH BÁO: {name}: {why} -> run này train lại từ đầu; bản cũ giữ ở {keep}"); continue
        # checkpoint có thể do bản notebook dùng thư mục làm việc khác tạo ra: trỏ mọi đường dẫn về WORK hiện tại
        targs["data"] = f"{WORK}/{os.path.basename(os.path.dirname(targs['data']))}/data.yaml"   # data_<variant>/data.yaml
        targs["project"], targs["save_dir"] = f"{WORK}/runs", dst
        shutil.copytree(src, dst, dirs_exist_ok=True)
        torch.save(ck, f"{dst}/weights/last.pt")
        print(f"KHÔI PHỤC {name}: đã xong {ep + 1}/{targs.get('epochs')} epoch, cell train sẽ in MID-RUN RESUME")
restore_unfinished()
'''

VERIFY = f'''# ==================== SO VỚI SỐ CỦA ANH ĐẠT (không thuộc code gốc) ====================
# Số gốc: ppe/benchmark/results/t4/yolo26s/state.json trong repo anh Đạt (nhúng lúc sinh notebook).
# Ngưỡng đặt TRƯỚC khi chạy, theo |Δ mAP50_test| của từng run (cùng seed, cùng code, khác môi trường):
#   <= 0.010 : KHỚP        (nhiễu seed ~0.002; khác phiên bản thư viện/driver cỡ vài phần nghìn)
#   <= 0.030 : LỆCH NHẸ    (cần giải thích, vd khác phiên bản ultralytics; không đủ để nói số sai)
#   >  0.030 : KHÔNG KHỚP  (số gốc không tái lập được với code gốc)
# Khoảng chênh v1fix − v1.1 (luận điểm rò rỉ dữ liệu): KHỚP nếu lệch <= 0.02 so với 0.2197 của anh ấy.
REF = {json.dumps(REF, indent=1)}
backup()
def verdict(d): return "KHỚP" if abs(d) <= 0.010 else "LỆCH NHẸ" if abs(d) <= 0.030 else "KHÔNG KHỚP"
rows = []
for k, r in REF.items():
    if k not in STATE: rows.append({{"run": k, "trạng thái": "CHƯA CHẠY"}}); continue
    me = STATE[k]
    mine = {{m: me[m] for m in ("mAP50_val", "mAP50_95_val", "mAP50_test", "mAP50_95_test")}}
    mine |= {{"helmet_ap50": me["ap50_test_per_class"].get("helmet"), "no_helmet_ap50": me["ap50_test_per_class"].get("no_helmet")}}
    row = {{"run": k}}
    for m in r: row[f"{{m}}_Đạt"], row[f"{{m}}_mình"], row[f"Δ_{{m}}"] = r[m], mine[m], round(mine[m] - r[m], 4)
    row["kết luận"] = verdict(row["Δ_mAP50_test"]); rows.append(row)
rep = pd.DataFrame(rows); display(rep)
done_ = [x for x in rows if "kết luận" in x]
def gap(src):
    g = {{v: [x[f"mAP50_test_{{src}}"] for x in done_ if f"_{{v}}_s" in x["run"]] for v in ("v1fix", "v1.1")}}
    return round(sum(g["v1fix"]) / len(g["v1fix"]) - sum(g["v1.1"]) / len(g["v1.1"]), 4) if all(g.values()) else None
gap_dat, gap_me = gap("Đạt"), gap("mình")
if gap_me is not None:
    print(f"Chênh v1fix − v1.1 (mAP50_test): anh Đạt {{gap_dat}} | chạy lại {{gap_me}} ->",
          "KHỚP" if abs(gap_me - gap_dat) <= 0.02 else "KHÔNG KHỚP")
import ultralytics, platform
env = {{"ultralytics": ultralytics.__version__, "torch": torch.__version__, "cuda": torch.version.cuda,
        "cudnn": torch.backends.cudnn.version(), "gpu": torch.cuda.get_device_name(0), "python": platform.python_version(),
        "seed_global": SEED_GLOBAL, "seeds_runs": SEEDS, "dataset_sha_ok": SUMS, "pin": "{PIN}",
        "note": "code gốc make_t4_notebooks.py, chỉ đổi dòng pip install sang bản ghim"}}
os.makedirs(f"{{WORK}}/results", exist_ok=True)
json.dump({{"rows": rows, "gap_dat": gap_dat, "gap_me": gap_me}}, open(f"{{WORK}}/results/verify_report.json", "w", encoding="utf-8"), indent=1, ensure_ascii=False)
json.dump(env, open(f"{{WORK}}/results/repro.json", "w", encoding="utf-8"), indent=1, ensure_ascii=False)
rep.to_csv(f"{{WORK}}/results/verify_report.csv", index=False); print(json.dumps(env, indent=1, ensure_ascii=False))
backup(); print("Đã sao lưu lên", DRIVE_DIR)
'''


def build():
    nb = T4.notebook("yolo26s")
    cells = nb["cells"]
    src = lambda c: "".join(c["source"])
    setup = next(c for c in cells if src(c).startswith("%pip install -q ultralytics"))
    new = src(setup).replace("%pip install -q ultralytics\n", f"%pip install -q {PIN}   # GHIM phiên bản (bản gốc: không ghim)\n", 1)
    assert new != src(setup); setup["source"] = new.splitlines(keepends=True)
    mk = lambda t, s: {"cell_type": t, "metadata": {}, "source": s.splitlines(keepends=True),
                       **({"outputs": [], "execution_count": None} if t == "code" else {})}
    intro = mk("markdown", "# Kiểm tra lại bảng T4 YOLO26s của anh Đạt (v1fix vs v1.1, seed 0 và 1) trên Colab\n"
                           "Các cell sau cell wrapper là **code gốc** của anh Đạt (`ppe/benchmark/kaggle/make_t4_notebooks.py`), "
                           f"chỉ ghim `{PIN}`. Ước tính ~2 h GPU T4 mỗi run, 4 run ≈ 8 h (có thể qua nhiều phiên Colab; tự resume).")
    train = next(i for i, c in enumerate(cells) if "MID-RUN RESUME" in src(c))
    cells = cells[:train] + [mk("code", RESUME)] + cells[train:]
    nb["cells"] = [intro, mk("code", WRAPPER)] + cells + [mk("markdown", "## So với số của anh Đạt"), mk("code", VERIFY)]
    # Colab có sẵn /kaggle/input CHỈ ĐỌC (lỗi Errno 30 lần chạy đầu 22/12) -> đổi mọi đường dẫn /kaggle/... sang
    # /content/kaggle/... Chỉ thay chuỗi đường dẫn, không đổi logic (test so cell gốc kiểm điều này).
    for c in nb["cells"]:
        if c["cell_type"] == "code":
            c["source"] = "".join(c["source"]).replace("/kaggle/", KROOT + "/").splitlines(keepends=True)
    nb["metadata"].update({"accelerator": "GPU", "colab": {"gpuType": "T4", "provenance": []}})
    return nb


if __name__ == "__main__":
    out = HERE / "verify_dat_t4_colab.ipynb"
    out.write_text(json.dumps(build(), indent=1, ensure_ascii=False), encoding="utf-8")
    print("written", out, "| repo:", REPO)
