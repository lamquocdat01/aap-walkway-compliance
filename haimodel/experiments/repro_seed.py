"""Cell SEED dùng chung cho mọi notebook thí nghiệm (chèn vào đầu notebook bởi các make_notebook*.py).
Mọi nguồn ngẫu nhiên lấy seed từ SEEDS; xem REPRODUCIBILITY.md."""

SEED_CELL = r'''# ==================== SEED: mọi nguồn ngẫu nhiên đều lấy từ đây (xem REPRODUCIBILITY.md) ====================
import os, random, hashlib, json, platform, glob
SEEDS = {"data": 0, "train": [0], "hpo": 0, "fold": 0}   # data: lấy mẫu/tập con; train: seed train; hpo; fold
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")   # cuBLAS tất định; phải đặt trước khi CUDA khởi tạo
WORKERS = 4                                                  # số worker nạp dữ liệu cố định (ảnh hưởng luồng augmentation)

def set_seed(s):
    """Seed random, numpy, torch (CPU + mọi GPU) và bật cuDNN tất định. Gọi trước mỗi run."""
    random.seed(s)
    try:
        import numpy as np; np.random.seed(s)
    except ImportError: pass
    try:
        import torch
        torch.manual_seed(s); torch.cuda.manual_seed_all(s)
        torch.backends.cudnn.deterministic = True; torch.backends.cudnn.benchmark = False
    except ImportError: pass

def rng(name, base=None):
    """RNG riêng cho từng việc, seed = sha256("<seed>:<name>"). Không dùng hash() của Python (đổi theo PYTHONHASHSEED).
    Thêm một bước ngẫu nhiên mới không làm lệch các bước cũ."""
    b = SEEDS["data"] if base is None else base
    return random.Random(int(hashlib.sha256(f"{b}:{name}".encode()).hexdigest()[:16], 16))

def sample_simple(items, n, name):
    """Lấy mẫu ngẫu nhiên đơn giản. Cùng name thì tập n nhỏ nằm trọn trong tập n lớn (hoán vị rồi lấy đầu)."""
    xs = sorted(items); rng(name).shuffle(xs); return sorted(xs[:n])

def sample_stratified(items, labels, n, name):
    """Lấy mẫu phân tầng: giữ tỉ lệ từng nhãn (phân bổ phần dư lớn nhất), mỗi tầng xáo bằng RNG riêng."""
    strata = {}
    for it, lb in sorted(zip(items, labels)): strata.setdefault(lb, []).append(it)
    total = len(items); quota = {lb: n * len(v) / total for lb, v in strata.items()}
    take = {lb: int(q) for lb, q in quota.items()}
    for lb in sorted(strata, key=lambda l: (-(quota[l] - take[l]), str(l)))[: n - sum(take.values())]: take[lb] += 1
    out = []
    for lb in sorted(strata, key=str):
        xs = list(strata[lb]); rng(f"{name}/{lb}").shuffle(xs); out += xs[: take[lb]]
    return sorted(out)

def sample_cluster(items, groups, n, name):
    """Lấy mẫu theo cụm: bốc NGUYÊN nhóm (vd group_v11) tới khi đủ >= n ảnh, để ảnh gần trùng không bị tách."""
    by = {}
    for it, g in sorted(zip(items, groups)): by.setdefault(g, []).append(it)
    keys = sorted(by, key=str); rng(name).shuffle(keys); out = []
    for k in keys:
        if len(out) >= n: break
        out += by[k]
    return sorted(out)

def group_kfold(items, groups, k, name):
    """Chia k fold theo nhóm: không nhóm nào nằm ở 2 fold; nhóm xáo bằng seed SEEDS['fold'], gán vào fold đang nhỏ nhất."""
    by = {}
    for it, g in sorted(zip(items, groups)): by.setdefault(g, []).append(it)
    keys = sorted(by, key=str); rng(name, SEEDS["fold"]).shuffle(keys)
    keys.sort(key=lambda g: -len(by[g]))            # nhóm lớn trước (sort ổn định giữ thứ tự xáo khi bằng nhau)
    folds = [[] for _ in range(k)]
    for g in keys: min(folds, key=len).extend(by[g])
    return [sorted(f) for f in folds]

def sha_list(xs): return hashlib.sha256("\n".join(sorted(map(str, xs))).encode()).hexdigest()
def sha_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""): h.update(b)
    return h.hexdigest()

def env_info():
    info = {"python": platform.python_version(), "PYTHONHASHSEED": os.environ.get("PYTHONHASHSEED"),
            "CUBLAS_WORKSPACE_CONFIG": os.environ.get("CUBLAS_WORKSPACE_CONFIG"), "workers": WORKERS}
    for mod in ("numpy", "torch", "ultralytics", "rfdetr", "pycocotools"):
        try: info[mod] = __import__(mod).__version__
        except Exception: pass
    try:
        import torch
        info.update(cuda=torch.version.cuda, cudnn=torch.backends.cudnn.version(),
                    gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None)
    except Exception: pass
    return info

def repro_add(section, key, value, path=None):
    """Ghi 'dấu vân tay' vào results/repro.json (section: data / weights / env / seeds)."""
    path = path or f"{WORK}/results/repro.json"
    d = json.load(open(path)) if os.path.exists(path) else {}
    d.setdefault(section, {})[key] = value
    json.dump(d, open(path, "w"), indent=1, sort_keys=True)

set_seed(SEEDS["data"])
'''
