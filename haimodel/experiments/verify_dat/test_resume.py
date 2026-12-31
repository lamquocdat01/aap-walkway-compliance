"""Test resume của verify_dat_t4_colab.ipynb trên CPU, dùng CHÍNH các cell trong notebook và train YOLO thật (dữ liệu giả).

Kịch bản lỗi 22/12: bị ngắt trong run đầu tiên (Drive có last.pt nhưng CHƯA có state.json), phiên sau dùng thư mục
làm việc khác. Kiểm: phiên 2 chạy tiếp đúng epoch, không train lại; phiên 3 bỏ qua run đã xong; checkpoint hỏng/đã strip
không làm notebook dừng và được giữ lại. Cần: torch, ultralytics==8.4.249, pandas. Usage: python test_resume.py
"""
import json, os, re, subprocess, sys, tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
KEY, EPOCHS, KILL_AFTER = "t4_yolo26s_v1fix_s0", 4, 2


def cells():
    nb = json.load(open(HERE / "verify_dat_t4_colab.ipynb", encoding="utf-8"))
    src = ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]
    pick = lambda mark: next(s for s in src if mark in s)
    wrapper = pick("COLAB WRAPPER")
    state = wrapper[wrapper.index("# 3) resume"):wrapper.index("def _loop()")]     # phần 3 + hàm backup()
    return state, pick("CONFIG (T4-1"), pick("def restore_unfinished"), pick("MID-RUN RESUME:")


def session(root, drive, kill):
    """Một phiên Colab: khởi tạo -> CONFIG -> RESUME -> train. kill: ngắt đột ngột sau KILL_AFTER epoch."""
    import glob, shutil, time, zipfile
    import numpy as np, torch
    from PIL import Image
    state, config, resume, train = [c.replace("/content/kaggle", root) for c in cells()]
    g = dict(os=os, glob=glob, json=json, shutil=shutil, time=time, zipfile=zipfile, torch=torch, DRIVE_DIR=drive)
    exec(state, g); exec(config, g)
    g["HP"].update(weights="yolo26n.pt", epochs=EPOCHS, imgsz=64, batch=4); g["SEEDS"], g["VARIANTS"] = [0], ["v1fix"]

    def prepare(variant):
        d = f"{g['WORK']}/data_{variant}"; rng = np.random.default_rng(0)
        for sp in ("train", "val", "test"):
            os.makedirs(f"{d}/{sp}/images", exist_ok=True); os.makedirs(f"{d}/{sp}/labels", exist_ok=True)
            for i in range(8):
                Image.fromarray(rng.integers(0, 255, (64, 64, 3), dtype="uint8")).save(f"{d}/{sp}/images/{i}.jpg")
                open(f"{d}/{sp}/labels/{i}.txt", "w").write("0 0.5 0.5 0.4 0.4\n")
        open(f"{d}/data.yaml", "w").write(f"path: {d}\ntrain: train/images\nval: val/images\ntest: test/images\nnames:\n  0: helmet\n")
        return f"{d}/data.yaml"
    g["prepare"] = prepare
    exec(resume, g)
    from ultralytics.engine.trainer import BaseTrainer
    orig = BaseTrainer.save_model
    def save_model(self):
        r = orig(self); print("SAVED_EPOCH", self.epoch + 1, flush=True)
        if kill and self.epoch + 1 == KILL_AFTER: g["backup"](); print("KILLED", flush=True); os._exit(9)
        return r
    BaseTrainer.save_model = save_model
    exec(train, g); g["backup"](); print("STATE", list(g["STATE"]), flush=True)


def run(root, drive, kill=False):
    p = subprocess.run([sys.executable, "-X", "utf8", __file__, "session", root, drive, str(int(kill))], cwd=os.path.dirname(drive),
                       capture_output=True, text=True, encoding="utf-8", env={**os.environ, "CUDA_VISIBLE_DEVICES": "-1"})
    out = p.stdout + p.stderr
    return p.returncode, out, [int(x) for x in re.findall(r"SAVED_EPOCH (\d+)", out)]


def check(name, ok, out=""):
    print("PASS" if ok else "FAIL", name)
    if not ok: print(out[-4000:]); sys.exit(1)


def main():
    import shutil
    T = Path(tempfile.mkdtemp(prefix="resume_")).as_posix(); drive = f"{T}/drive"; os.makedirs(drive)
    last = f"{drive}/runs/{KEY}/weights/last.pt"
    rc, out, ep = run(f"{T}/a", drive, kill=True)
    check(f"phiên 1 bị ngắt sau epoch {KILL_AFTER}, Drive có last.pt, chưa có state.json",
          rc == 9 and ep == [1, 2] and os.path.exists(last) and not os.path.exists(f"{drive}/state.json"), out)
    shutil.copytree(drive, f"{T}/x/drive"); shutil.copytree(drive, f"{T}/y/drive")
    shutil.rmtree(f"{T}/a")                                    # máy Colab cũ mất hẳn
    rc, out, ep = run(f"{T}/b", drive)
    check("phiên 2 (thư mục khác) resume, chỉ train các epoch còn lại",
          rc == 0 and "MID-RUN RESUME" in out and ep == [3, 4] and KEY in json.load(open(f"{drive}/state.json")) and not os.path.exists(f"{T}/a"), out)
    n = len(open(f"{drive}/runs/{KEY}/results.csv").read().splitlines()) - 1
    check(f"results.csv đủ {EPOCHS} epoch (có {n})", n == EPOCHS)
    rc, out, ep = run(f"{T}/c", drive)
    check("phiên 3 bỏ qua run đã xong", rc == 0 and "skip:" in out and ep == [], out)
    open(f"{T}/x/drive/runs/{KEY}/weights/last.pt", "wb").write(b"hong")
    rc, out, ep = run(f"{T}/x/w", f"{T}/x/drive")
    check("last.pt hỏng: cảnh báo, giữ bản cũ, train từ đầu", rc == 0 and "CẢNH BÁO" in out and ep == [1, 2, 3, 4]
          and any(f.startswith("last_") for f in os.listdir(f"{T}/x/drive/runs/{KEY}/weights")), out)
    shutil.copy(last, f"{T}/y/drive/runs/{KEY}/weights/last.pt")  # last.pt đã strip (epoch -1), chưa có state.json
    rc, out, ep = run(f"{T}/y/w", f"{T}/y/drive")
    check("last.pt đã train xong nhưng chưa chấm: cảnh báo, train từ đầu", rc == 0 and "CẢNH BÁO" in out and ep == [1, 2, 3, 4], out)
    shutil.rmtree(T, ignore_errors=True); print("TẤT CẢ PASS")


if __name__ == "__main__":
    session(sys.argv[2], sys.argv[3], sys.argv[4] == "1") if sys.argv[1:2] == ["session"] else main()
