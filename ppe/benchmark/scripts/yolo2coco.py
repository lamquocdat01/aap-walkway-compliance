"""YOLO split -> COCO ground truth, for the RF-DETR vs YOLO26s comparison (T5, 12-2026).

One converter is used by both the Kaggle notebook (kaggle/make_t5_rfdetr_notebooks.py writes this file into the
notebook verbatim) and the local evaluation (scripts/rfdetr_vs_yolo_eval.py), so the ground truth that pycocotools scores
is built once, the same way, for every model.

Conventions (fixed; scripts/e2pp_cluster_boot.py relies on the same order):
  * images of a split are taken in sorted file-name order; image_id = position in that order;
  * category_id = YOLO class index (0..11, order of data.yaml); boxes are COCO [x, y, w, h] in pixels;
  * annotation ids start at 1 (COCOeval stores matched ids and treats 0 as "no match");
  * files whose stem contains "_rfs" (repeat-factor copies, train only) are refused outside train.

RF-DETR >= 1.13 reads the Ultralytics YOLO layout directly, so the notebook trains it on the very folder YOLO26s
trains on (same images, same RFS copies). --layout roboflow writes a full COCO training layout
(train/ valid/ test/ with _annotations.coco.json) for older rfdetr releases or other COCO-only detectors.

Usage:
  python scripts/yolo2coco.py <yolo_root> --out <dir> [--splits test val] [--layout gt|roboflow]
         [--images link|copy] [--expect test=1795,5114]
"""
import json
import os
import shutil
from pathlib import Path

IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
SPLIT_DIR = {"train": "train", "val": "valid", "test": "test"}   # roboflow layout names


def yolo_names(root):
    import yaml
    nm = yaml.safe_load(open(Path(root) / "data.yaml", encoding="utf-8"))["names"]
    return [nm[k] for k in sorted(nm)] if isinstance(nm, dict) else list(nm)


def image_size(path):
    from PIL import Image
    with Image.open(path) as im:
        return im.size  # (W, H)


def split_files(root, split):
    """Image paths of a split in the canonical (sorted by name) order."""
    d = Path(root) / split / "images"
    files = sorted((p for p in d.iterdir() if p.suffix.lower() in IMG_EXT), key=lambda p: p.name)
    if split != "train":
        bad = [p.name for p in files if "_rfs" in p.stem]
        assert not bad, f"{split}: {len(bad)} repeat-factor copies outside train, e.g. {bad[:3]}"
    return files


def split_to_coco(root, split, names=None):
    """COCO dict of one YOLO split. Raises on malformed label lines or class ids outside names."""
    names = names or yolo_names(root)
    images, anns = [], []
    for i, ip in enumerate(split_files(root, split)):
        W, H = image_size(ip)
        images.append({"id": i, "file_name": ip.name, "width": W, "height": H})
        lp = Path(root) / split / "labels" / (ip.stem + ".txt")
        if not lp.exists():
            continue
        for ln, line in enumerate(lp.read_text(encoding="utf-8").splitlines(), 1):
            v = line.split()
            if not v:
                continue
            assert len(v) == 5, f"{lp}:{ln}: expected 'cls cx cy w h', got {len(v)} values"
            c = int(v[0])
            assert 0 <= c < len(names), f"{lp}:{ln}: class {c} outside 0..{len(names) - 1}"
            cx, cy, w, h = (float(x) for x in v[1:])
            x0, y0 = max(0.0, (cx - w / 2) * W), max(0.0, (cy - h / 2) * H)
            x1, y1 = min(float(W), (cx + w / 2) * W), min(float(H), (cy + h / 2) * H)
            bw, bh = x1 - x0, y1 - y0
            if bw <= 0 or bh <= 0:
                continue
            # ids from 1: pycocotools reads annotation id 0 as "unmatched"
            anns.append({"id": len(anns) + 1, "image_id": i, "category_id": c, "bbox": [x0, y0, bw, bh],
                         "area": bw * bh, "iscrowd": 0})
    cats = [{"id": k, "name": n, "supercategory": "ppe"} for k, n in enumerate(names)]
    return {"info": {"description": f"{Path(root).name}/{split} (yolo2coco)"},
            "images": images, "annotations": anns, "categories": cats}


def check_counts(coco, expect, split):
    """expect = (n_images, n_boxes) or None."""
    n_img, n_box = len(coco["images"]), len(coco["annotations"])
    print(f"  {split}: {n_img} images, {n_box} boxes")
    if expect:
        assert (n_img, n_box) == tuple(expect), f"{split}: got {n_img}/{n_box}, expected {expect[0]}/{expect[1]}"


def write_roboflow(root, out, splits, images="link", expect=None):
    """train/ valid/ test/ folders, images beside _annotations.coco.json (layout read by rfdetr's COCO loader)."""
    names = yolo_names(root)
    for sp in splits:
        coco = split_to_coco(root, sp, names)
        check_counts(coco, (expect or {}).get(sp), sp)
        d = Path(out) / SPLIT_DIR[sp]
        d.mkdir(parents=True, exist_ok=True)
        for im in coco["images"]:
            src, dst = Path(root) / sp / "images" / im["file_name"], d / im["file_name"]
            if dst.exists():
                continue
            if images == "link":
                try:
                    os.symlink(src.resolve(), dst)
                    continue
                except OSError:
                    pass  # no symlink privilege (Windows): copy instead
            shutil.copy2(src, dst)
        (d / "_annotations.coco.json").write_text(json.dumps(coco), encoding="utf-8")


def write_gt(root, out, splits, expect=None):
    """<out>/<split>.json only (ground truth for pycocotools); no image copies."""
    names = yolo_names(root)
    Path(out).mkdir(parents=True, exist_ok=True)
    paths = {}
    for sp in splits:
        coco = split_to_coco(root, sp, names)
        check_counts(coco, (expect or {}).get(sp), sp)
        paths[sp] = Path(out) / f"{sp}.json"
        paths[sp].write_text(json.dumps(coco), encoding="utf-8")
    return paths


# ---- CLI (not embedded in the Kaggle notebook) ----
def _parse_expect(items):
    out = {}
    for it in items or []:
        sp, v = it.split("=")
        a, b = v.split(",")
        out[sp] = (int(a), int(b))
    return out


def main():
    import argparse
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("root", help="YOLO dataset root (data.yaml, {train,val,test}/{images,labels})")
    ap.add_argument("--out", required=True)
    ap.add_argument("--splits", nargs="+", default=["train", "val", "test"], choices=["train", "val", "test"])
    ap.add_argument("--layout", default="gt", choices=["gt", "roboflow"])
    ap.add_argument("--images", default="link", choices=["link", "copy"], help="roboflow layout only")
    ap.add_argument("--expect", nargs="*", help="split=images,boxes, e.g. test=1795,5114 (v1-fix test)")
    a = ap.parse_args()
    exp = _parse_expect(a.expect)
    print(a.root, "->", a.out, f"({a.layout})")
    if a.layout == "gt":
        write_gt(a.root, a.out, a.splits, exp)
    else:
        write_roboflow(a.root, a.out, a.splits, a.images, exp)


if __name__ == "__main__":
    main()
