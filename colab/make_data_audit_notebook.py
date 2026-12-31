"""Generate notebooks/data_audit.ipynb (CPU job): ship the PPE-Unified v1.1 labels + image sizes home and build a
crop gallery for a visual label review. The analysis itself (bootstrap CI, AP per source, box sizes, label counts)
runs locally on the shipped labels: python colab/data_audit.py

Output (/content/out -> results/data_audit/):
  labels_v11.tar.gz   v1.1/{train,val,test}/labels, manifest.csv, data.yaml, FIXES.csv, sizes.csv (file, split, w, h)
  label_audit.html    48 random train crops per low-recall / rare class (+ every no_boots box), box drawn in red

  python colab/make_data_audit_notebook.py
  docker exec aap-colab bash -c 'cd /workspace && GPU= HOME=/tmp/acct1 bash run_colab.sh notebooks/data_audit.ipynb'
"""
import json
from pathlib import Path

CFG = '''RUN_TAG = "data_audit"
VARIANTS = ["v1.1"]
SEEDS = [0]
DATASET = "quocdatlam/ppe-unified-v1fix-v11"
INPUT, OUT = "/content/input", "/content/out"
AUDIT = {"goggles": 48, "no_goggles": 48, "gloves": 48, "no_gloves": 48, "no_boots": 999}
'''

MAIN = r'''import os, sys, subprocess, glob, time, json, tarfile, io, base64, random
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "kaggle"], check=True)
os.makedirs(OUT, exist_ok=True)
if not glob.glob(f"{INPUT}/**/manifest.csv", recursive=True):
    os.environ["KAGGLE_API_TOKEN"] = open("/content/kaggle_api_token.txt").read().strip()
    subprocess.run(["kaggle", "datasets", "download", "-d", DATASET, "-p", INPUT, "--unzip"], check=True)
import pandas as pd, yaml
from PIL import Image, ImageDraw
R = [os.path.dirname(m) for m in glob.glob(f"{INPUT}/**/manifest.csv", recursive=True)
     if "group_v11" in pd.read_csv(m, nrows=1).columns][0]
names = yaml.safe_load(open(f"{R}/data.yaml"))["names"]
names = [names[k] for k in sorted(names)] if isinstance(names, dict) else names
rows = []
for sp in ("train", "val", "test"):
    for p in sorted(glob.glob(f"{R}/{sp}/images/*")):
        with Image.open(p) as im: rows.append((os.path.basename(p), sp, *im.size))
pd.DataFrame(rows, columns=["file", "split", "w", "h"]).to_csv(f"{R}/sizes.csv", index=False)
with tarfile.open(f"{OUT}/labels_v11.tar.gz", "w:gz") as t:
    for sp in ("train", "val", "test"):
        t.add(f"{R}/{sp}/labels", arcname=f"v1.1/{sp}/labels")
    for f in ("manifest.csv", "data.yaml", "FIXES.csv", "sizes.csv"):
        if os.path.exists(f"{R}/{f}"): t.add(f"{R}/{f}", arcname=f"v1.1/{f}")
print("labels packed", os.path.getsize(f"{OUT}/labels_v11.tar.gz") // 1024, "KB")

src = pd.read_csv(f"{R}/manifest.csv").set_index("file")["source"].to_dict()
boxes = {c: [] for c in AUDIT}
for lf in glob.glob(f"{R}/train/labels/*.txt"):
    for ln in open(lf):
        v = ln.split()
        if len(v) == 5 and names[int(v[0])] in boxes:
            boxes[names[int(v[0])]].append((os.path.basename(lf)[:-4], *map(float, v[1:])))
img = {os.path.splitext(os.path.basename(p))[0]: p for p in glob.glob(f"{R}/train/images/*")}
random.seed(0)
html = ["<html><meta charset='utf-8'><body><h2>Label audit: random train boxes (red), 30% context</h2>"]
for c, k in AUDIT.items():
    sel = random.sample(boxes[c], min(k, len(boxes[c])))
    html.append(f"<h3>{c}: {len(sel)} of {len(boxes[c])} train boxes</h3><div>")
    for stem, x, y, w, h in sel:
        im = Image.open(img[stem]).convert("RGB"); W, H = im.size
        x0, y0, x1, y1 = (x - w / 2) * W, (y - h / 2) * H, (x + w / 2) * W, (y + h / 2) * H
        px, py = max(0.3 * (x1 - x0), 20), max(0.3 * (y1 - y0), 20)
        cx0, cy0 = max(0, x0 - px), max(0, y0 - py)
        cr = im.crop((cx0, cy0, min(W, x1 + px), min(H, y1 + py)))
        ImageDraw.Draw(cr).rectangle((x0 - cx0, y0 - cy0, x1 - cx0, y1 - cy0), outline=(255, 0, 0), width=2)
        cr.thumbnail((160, 160)); b = io.BytesIO(); cr.save(b, "JPEG", quality=75)
        html.append(f"<figure style='display:inline-block;margin:3px'><img src='data:image/jpeg;base64,"
                    f"{base64.b64encode(b.getvalue()).decode()}'><figcaption style='font-size:9px'>"
                    f"{src.get(img[stem].split('/')[-1], '?')}: {stem[:28]}</figcaption></figure>")
    html.append("</div>")
open(f"{OUT}/label_audit.html", "w").write("".join(html) + "</body></html>")
open(f"{OUT}/MANIFEST.txt", "w").write("labels_v11.tar.gz\nlabel_audit.html\n")
print("done")
'''

cell = lambda s: {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
                  "source": s.splitlines(keepends=True)}
nb = {"nbformat": 4, "nbformat_minor": 5,
      "metadata": {"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"},
                   "language_info": {"name": "python"}},
      "cells": [{"cell_type": "markdown", "metadata": {}, "source": ["# Data audit PPE-Unified v1.1 (CPU)"]},
                cell(CFG), cell(MAIN)]}
out = Path(__file__).resolve().parent / "notebooks" / "data_audit.ipynb"
out.write_text(json.dumps(nb, indent=1), encoding="utf-8")
print("written", out)
