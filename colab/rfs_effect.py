"""Exact effect of repeat-factor sampling (RFS) on the v1.1 train split: images and boxes per class before/after.

Replays the DATA cell of ppe/benchmark/kaggle/make_t4_notebooks.py (RFS_T 0.15, REPEAT_CAP 4) on the train labels
read straight from the Kaggle zip, so the numbers are those every Colab run trained on. Must reproduce the logged
"+1923 RFS copies".
  python colab/rfs_effect.py --zip D:/tmp/ppe_v11/ppe-unified-v1fix-v11.zip
"""
import argparse
import json
import zipfile
from collections import Counter
from math import sqrt
from pathlib import PurePosixPath

NAMES = ["helmet", "no_helmet", "vest", "no_vest", "gloves", "no_gloves", "goggles", "no_goggles", "boots",
         "no_boots", "mask", "no_mask"]
RFS_T, REPEAT_CAP = 0.15, 4

ap = argparse.ArgumentParser()
ap.add_argument("--zip", required=True)
ap.add_argument("--out")
a = ap.parse_args()
with zipfile.ZipFile(a.zip) as z:
    imgs = [n for n in z.namelist() if n.startswith("v1.1/train/images/") and not n.endswith("/")]
    labels = {}
    for n in z.namelist():
        if n.startswith("v1.1/train/labels/") and n.endswith(".txt"):
            labels[PurePosixPath(n).stem] = [int(ln.split()[0]) for ln in z.read(n).decode().splitlines() if ln.strip()]
n = len(imgs)
img_classes = {s: Counter(c) for s, c in labels.items()}
f_c = {c: sum(1 for s in img_classes.values() if c in s) / max(1, n) for c in range(12)}
r_c = {c: max(1.0, sqrt(RFS_T / max(f, 1e-6))) for c, f in f_c.items()}
added, box_after, img_after = 0, Counter(), Counter()
box_before, img_before = Counter(), Counter()
for cnt in img_classes.values():
    box_before.update(cnt)
    img_before.update(set(cnt))
    copies = 1
    if cnt:
        r = min(REPEAT_CAP, max(r_c[c] for c in cnt))
        if r >= 1.5:
            copies = int(round(r))
    added += copies - 1
    for c, k in cnt.items():
        box_after[c] += k * copies
    for c in cnt:
        img_after[c] += copies
print(f"train images {n}, RFS copies +{added} -> {n + added}; boxes {sum(box_before.values())} -> "
      f"{sum(box_after.values())}")
print(f"{'class':11s} {'f_c':>6s} {'r_c':>5s} {'img':>6s} {'img_rfs':>7s} {'box':>6s} {'box_rfs':>7s} {'x':>5s}")
rows = []
for c, nm in enumerate(NAMES):
    rows.append({"class": nm, "f_c": round(f_c[c], 4), "r_c": round(r_c[c], 2), "img": img_before[c],
                 "img_rfs": img_after[c], "box": box_before[c], "box_rfs": box_after[c],
                 "x": round(box_after[c] / max(box_before[c], 1), 2)})
    r = rows[-1]
    print(f"{nm:11s} {r['f_c']:6.3f} {r['r_c']:5.2f} {r['img']:6d} {r['img_rfs']:7d} {r['box']:6d} {r['box_rfs']:7d} "
          f"{r['x']:5.2f}")
mx = max(box_after.values())
print("imbalance max/min box: before", round(max(box_before.values()) / min(box_before.values()), 1),
      "after", round(mx / min(box_after.values()), 1))
if a.out:
    json.dump({"train_images": n, "rfs_copies": added, "train_boxes": sum(box_before.values()),
               "train_boxes_rfs": sum(box_after.values()), "per_class": rows}, open(a.out, "w"), indent=1)
