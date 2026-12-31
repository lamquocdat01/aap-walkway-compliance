"""Chạy B_RUN đầu-cuối với rfdetr + torch.cuda giả, để bắt lỗi xảy ra SAU khi train (trước đây mất 1h GPU mỗi lần)."""
import os, sys, types, random, tempfile, json
from pathlib import Path
import numpy as np
from PIL import Image
sys.path.insert(0, sys.argv[1]); import make_notebooks as M

NAMES = ["helmet", "no_helmet", "vest", "no_vest", "gloves", "no_gloves", "goggles", "no_goggles", "boots", "no_boots", "mask", "no_mask"]
tmp = Path(tempfile.mkdtemp()); root = tmp / "in" / "ds" / "v1.1"; rnd = random.Random(1)
for sp, n in (("train", 80), ("val", 30), ("test", 15)):
    (root / sp / "images").mkdir(parents=True); (root / sp / "labels").mkdir(parents=True)
    for i in range(n):
        Image.new("RGB", (64, 48)).save(root / sp / "images" / f"{sp}{i}.jpg")
        cls = [0, 1] if i % 2 else [0]
        (root / sp / "labels" / f"{sp}{i}.txt").write_text("".join(f"{c} 0.5 0.5 0.2 0.2\n" for c in cls))
(root / "manifest.csv").write_text("file,split,source,group_v11\nx,train,A,g1\n")
(root / "data.yaml").write_text("names:\n" + "".join(f"  {i}: {n}\n" for i, n in enumerate(NAMES)))

# ---- rfdetr giả: train ghi checkpoint, predict trả box đúng tâm + 1 box id ngoài danh sách ----
class FakeDet:
    def __init__(s, w, h):
        s.xyxy = np.array([[0.4 * w, 0.4 * h, 0.6 * w, 0.6 * h]] * 3); s.confidence = np.array([0.9, 0.8, 0.01])
        s.class_id = np.array([0, 1, 2]); s.data = {"class_name": np.array(["helmet", "no_helmet", ""], dtype=object)}
class FakeRF:
    def __init__(s):
        s.class_names = ["helmet", "no_helmet"]
        s.model = types.SimpleNamespace(model=types.SimpleNamespace(parameters=lambda: [types.SimpleNamespace(numel=lambda: 1_000_000)] * 32))
    def train(s, **kw): os.makedirs(kw["output_dir"], exist_ok=True); open(f'{kw["output_dir"]}/checkpoint_best_total.pth', "w").write("x"); open(f'{kw["output_dir"]}/checkpoint.pth', "w").write("x")
    @classmethod
    def from_checkpoint(c, p): return c()
    def predict(s, paths, threshold=0.5):
        one = isinstance(paths, str); paths = [paths] if one else paths
        out = [FakeDet(*Image.open(p).size) for p in paths]; return out[0] if one else out
fake = types.ModuleType("rfdetr"); fake.RFDETRSmall = FakeRF
def _ga(name): raise AttributeError(f"module 'rfdetr' has no attribute {name!r}")   # giống bản thật: không có __version__
fake.__getattr__ = _ga
sys.modules["rfdetr"] = fake
import importlib.metadata as im
_v = im.version; im.version = lambda n: "1.13.2-fake" if n == "rfdetr" else _v(n)
# torch giả (máy này không có torch): chỉ các hàm notebook gọi
torch = types.ModuleType("torch"); torch.__version__ = "0-fake"; torch.manual_seed = lambda s: None
torch.version = types.SimpleNamespace(cuda=None)
torch.backends = types.SimpleNamespace(cudnn=types.SimpleNamespace(version=lambda: None, deterministic=False, benchmark=True))
class _OOM(Exception): pass
torch.cuda = types.SimpleNamespace(get_device_name=lambda *a: "FAKE-GPU", is_available=lambda: True, manual_seed_all=lambda s: None,
                                   synchronize=lambda: None, empty_cache=lambda: None, OutOfMemoryError=_OOM)
sys.modules["torch"] = torch

os.chdir(tmp); os.environ["EXP_INPUT"] = str(tmp / "in")
g = {"NB_TAG": "B_"}
exec(M.SEED_CELL + M.COMMON, g); exec(M.EVAL, g)
g["QUICK_TEST"] = False; g["torch"] = torch
src = M.B_RUN.replace("for n in [2000, 6000]:", "for n in [20, 40]:")
assert src != M.B_RUN
exec(src, g)
st = json.load(open(tmp / "work" / "state.json"))
for k, v in st.items():
    print(k, {x: v.get(x) for x in ("helmet_ap50", "no_helmet_ap50", "dropped_dets", "max_class_id", "rfdetr")})
    assert v["helmet_ap50"] > 0.9 and v["dropped_dets"] > 0 and v["rfdetr"] == "1.13.2-fake"
print("B MOCK END-TO-END PASSED")
