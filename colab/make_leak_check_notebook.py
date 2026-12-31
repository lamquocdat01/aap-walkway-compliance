"""Generate notebooks/leak_check.ipynb: pixel-level test <-> train/val duplicate check of PPE-Unified v1.1 on Colab.

Three detectors on the SAME images, each test image compared with every train+val image:
  * MD5            exact byte copies
  * pHash (64 bit) near copies (resize / re-encode / colour); also against the horizontally flipped test image
  * DINOv2-small   semantic near duplicates (adjacent video frames, small crops); cosine of the CLS embedding
Positive control: the same detectors on the v1fix split, which ERRATA.md says leaks (6,059 copy-level pairs at cos
0.98 by FAISS top-5). If the detectors find many pairs there and ~0 on v1.1, the v1.1 result is credible.

Output (/content/out, fetched by run_colab.sh into results/leak_check/):
  leak_summary.json  ~20 lines: counts per detector/threshold for v1.1 and v1fix   <- the only file to read
  leak_pairs.csv     v1.1 test images whose nearest train/val image passes a loose threshold
  leak_pairs.html    thumbnails of the 60 closest v1.1 pairs, for a visual check

  python colab/make_leak_check_notebook.py
  docker exec aap-colab bash leak_check_run.sh          # tries the Colab accounts until one has a GPU
"""
import json
from pathlib import Path

DATASET = "quocdatlam/ppe-unified-v1fix-v11"

CFG = f'''# ==================== CONFIG (leak check) ====================
RUN_TAG = "leak_check"
VARIANTS = ["v1.1"]
SEEDS = [0]
DATASET = {DATASET!r}
INPUT, OUT = "/content/input", "/content/out"
'''

SETUP = '''import os, sys, subprocess, glob, time, json
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "kaggle", "imagehash"], check=True)
os.makedirs(OUT, exist_ok=True)
import torch
assert torch.cuda.is_available(), "No GPU"
print("GPU:", torch.cuda.get_device_name(0))
if not glob.glob(f"{INPUT}/**/manifest.csv", recursive=True):
    os.environ["KAGGLE_API_TOKEN"] = open("/content/kaggle_api_token.txt").read().strip()
    t0 = time.time()
    subprocess.run(["kaggle", "datasets", "download", "-d", DATASET, "-p", INPUT, "--unzip"], check=True)
    print(f"downloaded in {(time.time() - t0) / 60:.1f} min")
'''

MAIN = r'''import hashlib, base64, io
import numpy as np, pandas as pd, imagehash
from PIL import Image
from concurrent.futures import ThreadPoolExecutor
from transformers import AutoImageProcessor, AutoModel

roots = {}
for m in glob.glob(f"{INPUT}/**/manifest.csv", recursive=True):
    cols = pd.read_csv(m, nrows=1).columns
    roots["v1.1" if "group_v11" in cols else "v1fix"] = os.path.dirname(m)
print(roots)
assert set(roots) == {"v1.1", "v1fix"}
R = roots["v1.1"]
man = {v: pd.read_csv(f"{r}/manifest.csv") for v, r in roots.items()}
path = {}
for sp in ("train", "val", "test"):
    for p in glob.glob(f"{R}/{sp}/images/*"):
        path[os.path.basename(p)] = p
files = sorted(path)
assert set(files) == set(man["v1.1"].file) == set(man["v1fix"].file), "image sets differ"
idx = {f: i for i, f in enumerate(files)}
N = len(files); print("images", N)

def feats(f):
    p = path[f]; b = open(p, "rb").read()
    im = Image.open(io.BytesIO(b)).convert("RGB")
    h = imagehash.phash(im); hf = imagehash.phash(im.transpose(Image.FLIP_LEFT_RIGHT))
    pack = lambda x: int("".join("1" if v else "0" for v in x.hash.flatten()), 2)
    return hashlib.md5(b).hexdigest(), pack(h), pack(hf)
t0 = time.time()
with ThreadPoolExecutor(8) as ex:
    F = list(ex.map(feats, files))
md5 = np.array([x[0] for x in F]); ph = np.array([x[1] for x in F], np.uint64); phf = np.array([x[2] for x in F], np.uint64)
print(f"md5+phash {time.time() - t0:.0f}s")

proc = AutoImageProcessor.from_pretrained("facebook/dinov2-small")
net = AutoModel.from_pretrained("facebook/dinov2-small").cuda().half().eval()
E = np.zeros((N, 384), np.float32); t0 = time.time()
def load(f): return Image.open(path[f]).convert("RGB")
with ThreadPoolExecutor(8) as ex, torch.no_grad():
    for s in range(0, N, 128):
        ims = list(ex.map(load, files[s:s + 128]))
        x = proc(images=ims, return_tensors="pt")["pixel_values"].cuda().half()
        e = net(pixel_values=x).last_hidden_state[:, 0].float()
        E[s:s + len(ims)] = torch.nn.functional.normalize(e, dim=1).cpu().numpy()
print(f"dinov2 {time.time() - t0:.0f}s")
Et = torch.from_numpy(E).cuda()

TABLE = np.array([bin(i).count("1") for i in range(256)], np.uint8)
def hamming(q, base):  # q: (k,) uint64, base: (n,) uint64 -> (k, n)
    x = (q[:, None] ^ base[None, :]).view(np.uint8).reshape(len(q), len(base), 8)
    return TABLE[x].sum(-1)

def check(variant):
    m = man[variant].set_index("file")
    te = np.array([idx[f] for f in files if m.at[f, "split"] == "test"])
    tv = np.array([idx[f] for f in files if m.at[f, "split"] != "test"])
    md5_tv = set(md5[tv])
    exact = int(sum(md5[i] in md5_tv for i in te))
    best_h = np.full(len(te), 64); best_hj = np.zeros(len(te), int)
    for s in range(0, len(te), 64):
        q = te[s:s + 64]
        d = np.minimum(hamming(ph[q], ph[tv]), hamming(phf[q], ph[tv]))
        best_h[s:s + 64] = d.min(1); best_hj[s:s + 64] = tv[d.argmin(1)]
    S = Et[te] @ Et[tv].T
    cos, j = S.max(1); cos = cos.cpu().numpy(); cj = tv[j.cpu().numpy()]
    n_pairs = {t: int((S >= t).sum()) for t in (0.98, 0.95)}
    out = {"test_images": int(len(te)), "trainval_images": int(len(tv)),
           "md5_exact_test_images": exact,
           "phash_test_images_dist<=0": int((best_h <= 0).sum()), "phash_test_images_dist<=4": int((best_h <= 4).sum()),
           "phash_test_images_dist<=8": int((best_h <= 8).sum()),
           "dinov2_test_images_cos>=0.98": int((cos >= 0.98).sum()), "dinov2_test_images_cos>=0.95": int((cos >= 0.95).sum()),
           "dinov2_test_images_cos>=0.90": int((cos >= 0.90).sum()),
           "dinov2_pairs_cos>=0.98": n_pairs[0.98], "dinov2_pairs_cos>=0.95": n_pairs[0.95],
           "dinov2_nearest_cos_p50_p99_max": [round(float(np.percentile(cos, p)), 4) for p in (50, 99)] + [round(float(cos.max()), 4)]}
    df = pd.DataFrame({"test": [files[i] for i in te], "nearest_cos": cos.round(4),
                       "nearest_cos_file": [files[i] for i in cj],
                       "nearest_cos_split": [m.at[files[i], "split"] for i in cj],
                       "phash_dist": best_h, "nearest_phash_file": [files[i] for i in best_hj]})
    return out, df.sort_values("nearest_cos", ascending=False)

summary = {}
for v in ("v1.1", "v1fix"):
    summary[v], df = check(v); print(v, json.dumps(summary[v]))
    if v == "v1.1":
        df[(df.nearest_cos >= 0.90) | (df.phash_dist <= 8)].to_csv(f"{OUT}/leak_pairs.csv", index=False)
        top = df.head(60)
summary["note"] = ("v1fix is the positive control (known leaky). Counts are test images whose nearest train/val "
                   "image passes the threshold; phash includes the flipped test image.")
json.dump(summary, open(f"{OUT}/leak_summary.json", "w"), indent=1)

def thumb(f):
    im = Image.open(path[f]).convert("RGB"); im.thumbnail((240, 240)); b = io.BytesIO(); im.save(b, "JPEG", quality=70)
    return "data:image/jpeg;base64," + base64.b64encode(b.getvalue()).decode()
rows = "".join(f"<tr><td>{r.nearest_cos} / {r.phash_dist}</td><td><img src='{thumb(r.test)}'><br>{r.test}</td>"
               f"<td><img src='{thumb(r.nearest_cos_file)}'><br>{r.nearest_cos_file} ({r.nearest_cos_split})</td></tr>"
               for r in top.itertuples())
open(f"{OUT}/leak_pairs.html", "w").write(
    "<html><meta charset='utf-8'><body><h3>v1.1: 60 test images closest to train/val (DINOv2 cos / pHash dist)</h3>"
    f"<table border=1>{rows}</table></body></html>")
open(f"{OUT}/MANIFEST.txt", "w").write("leak_summary.json\nleak_pairs.csv\nleak_pairs.html\n")
print(json.dumps(summary, indent=1))
'''


def cell(src):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
            "source": src.splitlines(keepends=True)}


nb = {"nbformat": 4, "nbformat_minor": 5,
      "metadata": {"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"},
                   "language_info": {"name": "python"}, "accelerator": "GPU"},
      "cells": [{"cell_type": "markdown", "metadata": {}, "source": ["# Leak check PPE-Unified v1.1 (test vs train+val)"]},
                cell(CFG), cell(SETUP), cell(MAIN)]}
out = Path(__file__).resolve().parent / "notebooks" / "leak_check.ipynb"
out.write_text(json.dumps(nb, indent=1), encoding="utf-8")
print("written", out)
