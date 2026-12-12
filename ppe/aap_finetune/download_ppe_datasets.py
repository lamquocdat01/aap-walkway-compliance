#!/usr/bin/env python3
"""
PPE Dataset Download Pipeline -- DS-01 to DS-04
Prepares training data for yolo26s_PPE_01.onnx (nc=8).

Target schema -- nc=8 (matches yolo26s_PPE_01.onnx):
  {0:glove, 1:goggles, 2:helmet, 3:mask,
   4:no_glove, 5:no_goggles, 6:no_helmet, 7:no_mask}

Usage:
    python tools/download_ppe_datasets.py --all
    python tools/download_ppe_datasets.py --ds01        # SH17 (git clone)
    python tools/download_ppe_datasets.py --ds02        # CHV (Roboflow API)
    python tools/download_ppe_datasets.py --ds03        # SHEL5K nc8 (Kaggle eval data)
    python tools/download_ppe_datasets.py --ds04        # Construction-PPE (Ultralytics)
    python tools/download_ppe_datasets.py --merge-only  # Regenerate merged_ppe.yaml
    python tools/download_ppe_datasets.py --stats       # Class distribution for all datasets
"""

import argparse
import json
import os
import random
import shutil
import subprocess
import sys
import urllib.error
import urllib.request
import zipfile
from collections import defaultdict
from pathlib import Path

# ──────────────────────────────────────────────────────────────────────────────
# Constants
# ──────────────────────────────────────────────────────────────────────────────

TRAINING_DIR = Path("data/training")

PPE_NC8_NAMES = [
    "glove", "goggles", "helmet", "mask",
    "no_glove", "no_goggles", "no_helmet", "no_mask",
]

# DS-01: SH17 Dataset (CC BY-NC-SA 4.0)
# DOI: 10.1016/j.jnlssr.2024.09.002
# Actual 17 class names from sh17.yaml (repo contains labels only, no images)
SH17_CLASS_MAP = {
    "Helmet":            2,   # → helmet
    "Gloves":            0,   # → glove
    "Glasses":           1,   # → goggles
    "Face-mask-medical": 3,   # → mask
    "Face-guard":        3,   # → mask
    # All others → None (SKIP)
    "Person":            None,
    "Head":              None,
    "Face":              None,
    "Ear":               None,
    "Earmuffs":          None,
    "Hands":             None,
    "Foot":              None,
    "Shoes":             None,
    "Safety-vest":       None,
    "Tools":             None,
    "Medical-suit":      None,
    "Safety-suit":       None,
}

# DS-02: CHV via Roboflow (CC BY 4.0)
# DOI: 10.1080/23311916.2024.2333209
CHV_CLASS_MAP = {
    "helmet":       2, "hard-hat":    2, "Hardhat":     2,
    "goggles":      1,
    "glove":        0, "gloves":      0,
    "mask":         3, "face-mask":   3,
    "no-helmet":    6, "no-hard-hat": 6, "NO-Hardhat":  6, "head": 6,
    "no-glove":     4, "no-gloves":   4,
    "no-mask":      7,
    "no-goggles":   5,
    "person":       None, "vest":        None, "safety-vest": None,
    "boots":        None, "no-vest":     None, "no-boots":    None,
    "no-shoes":     None,
}

# DS-03: SHEL5K via Kaggle (andrewmvd/hard-hat-detection, CC0-1.0)
# Reuses data/eval/shel5k/ if already downloaded; Pascal VOC XML format
# Original paper: DOI:10.3390/s22062315 (Sensors 2022)
# VOC label names: helmet → 2, head → 6 (no_helmet), person → skip
# (class map defined locally inside dl_shel5k_nc8)

# DS-04: Construction-PPE (Ultralytics 2025, AGPL-3.0)
# Actual classes from live yaml (1,132 train / 143 val / 141 test images)
# WARNING: AGPL-3.0 requires open-sourcing derivative works if distributed
CONSTRUCTION_PPE_CLASS_MAP = {
    "helmet":    2,   # → helmet
    "gloves":    0,   # → glove  (plural in dataset)
    "goggles":   1,   # → goggles
    "no_helmet": 6,   # → no_helmet
    "no_goggle": 5,   # → no_goggles  (singular in dataset)
    "no_gloves": 4,   # → no_glove
    # SKIP:
    "vest":      None,
    "boots":     None,
    "none":      None,
    "Person":    None,
    "no_boots":  None,
}

# ──────────────────────────────────────────────────────────────────────────────
# Helpers
# ──────────────────────────────────────────────────────────────────────────────

def _banner(msg: str) -> None:
    print(f"\n{'='*60}")
    print(f"  {msg}")
    print(f"{'='*60}")


def _progress(count: int, block_size: int, total: int) -> None:
    pct = count * block_size / total * 100 if total > 0 else 0
    mb = count * block_size / 1024 / 1024
    print(f"\r  {min(pct, 100):.1f}%  {mb:.1f} MB", end="", flush=True)


def _check_ready(path: Path, min_images: int = 10) -> bool:
    """True if directory exists and contains at least min_images image files."""
    if not path.exists():
        return False
    imgs = (
        list(path.rglob("*.jpg"))
        + list(path.rglob("*.jpeg"))
        + list(path.rglob("*.png"))
    )
    return len(imgs) >= min_images


def _remap_label_by_idx(src: Path, idx_map: dict, dst: Path) -> tuple:
    """
    Remap class indices in a YOLO label file.
    idx_map: {old_idx: new_idx} — None value means skip the box.
    Returns (kept, skipped).
    """
    if not src.exists():
        dst.write_text("", encoding="utf-8")
        return 0, 0
    lines = src.read_text(encoding="utf-8").strip().split("\n")
    out, kept, skipped = [], 0, 0
    for line in lines:
        if not line.strip():
            continue
        parts = line.split()
        new_cls = idx_map.get(int(parts[0]))
        if new_cls is None:
            skipped += 1
            continue
        parts[0] = str(new_cls)
        out.append(" ".join(parts))
        kept += 1
    dst.write_text("\n".join(out), encoding="utf-8")
    return kept, skipped


def _count_class_dist(labels_dir: Path) -> dict:
    dist: dict = defaultdict(int)
    for lbl in labels_dir.rglob("*.txt"):
        for line in lbl.read_text(encoding="utf-8").strip().split("\n"):
            if line.strip():
                try:
                    dist[int(line.split()[0])] += 1
                except (ValueError, IndexError):
                    pass
    return dict(dist)


def _print_summary(ds_name: str, out_base: Path) -> None:
    print(f"\n--- {ds_name} summary ---")
    total_img = 0
    for split in ("train", "val", "test"):
        img_d = out_base / split / "images"
        lbl_d = out_base / split / "labels"
        if img_d.exists():
            n_img = len(list(img_d.glob("*.*")))
            n_lbl = len(list(lbl_d.glob("*.txt"))) if lbl_d.exists() else 0
            print(f"  {split:5s}: {n_img:6d} images  {n_lbl:6d} labels")
            total_img += n_img
    print(f"  {'total':5s}: {total_img:6d} images")
    train_lbl = out_base / "train" / "labels"
    if train_lbl.exists():
        dist = _count_class_dist(train_lbl)
        print("  Class distribution (train labels):")
        for cls_id, name in enumerate(PPE_NC8_NAMES):
            count = dist.get(cls_id, 0)
            bar = "█" * min(count // 200, 30)
            print(f"    [{cls_id}] {name:<12s}: {count:6d}  {bar}")


def _validate_mapping(actual_names: list, class_map: dict, ds_label: str) -> tuple:
    """
    Validate actual_names against class_map.
    Returns (name_to_nc8 dict, ok bool).
    Warns on unmapped names; asks user confirm before continuing.
    """
    unmapped = [n for n in actual_names if n not in class_map]
    if unmapped:
        print(f"  WARNING [{ds_label}]: {len(unmapped)} class(es) not in mapping:")
        for n in unmapped:
            print(f"    '{n}'  ← will be SKIPPED")
        try:
            ans = input("  Continue with these classes skipped? (y/N): ").strip().lower()
        except EOFError:
            ans = "n"
        if ans != "y":
            print("  Aborted by user.")
            return {}, False
    name_to_nc8 = {n: class_map.get(n) for n in actual_names}
    return name_to_nc8, True


def _load_yaml_names(path: Path) -> list:
    """
    Extract 'names' list from a YOLO data.yaml file.
    Tries PyYAML first, falls back to manual line parsing.
    """
    try:
        import yaml  # type: ignore
        with open(path, encoding="utf-8") as f:
            data = yaml.safe_load(f)
        names = data.get("names", [])
        if isinstance(names, dict):
            # YAML dict format: {0: name0, 1: name1, ...}
            names = [names[i] for i in sorted(names)]
        return names
    except ImportError:
        pass
    # Fallback: parse 'names: [a, b, c]' line manually
    text = path.read_text(encoding="utf-8")
    for line in text.split("\n"):
        stripped = line.strip()
        if stripped.startswith("names:"):
            val = stripped.split(":", 1)[1].strip()
            if val.startswith("["):
                return [x.strip().strip("\"'") for x in val.strip("[]").split(",")]
    return []


def _write_dataset_yaml(out_base: Path, header: str, val_dir: str = "val") -> None:
    abs_path = out_base.resolve().as_posix()
    content = (
        f"{header}\n"
        f"path: {abs_path}\n"
        f"train: train/images\n"
        f"val:   {val_dir}/images\n"
        f"test:  test/images\n"
        f"nc: 8\n"
        f"names: {PPE_NC8_NAMES}\n"
    )
    (out_base / "dataset.yaml").write_text(content, encoding="utf-8")
    print(f"  dataset.yaml written → {out_base}/dataset.yaml")


# ──────────────────────────────────────────────────────────────────────────────
# DS-01: SH17
# ──────────────────────────────────────────────────────────────────────────────

def dl_sh17() -> bool:
    _banner("DS-01 — SH17 Dataset (CC BY-NC-SA 4.0)")
    raw_dir  = TRAINING_DIR / "sh17_raw"
    out_base = TRAINING_DIR / "sh17_yolo"

    if _check_ready(out_base / "train" / "images"):
        print(f"  Already exists: {out_base} — skipping.")
        _print_summary("DS-01 SH17", out_base)
        return True

    # Clone repo (shallow to save bandwidth)
    if not (raw_dir / ".git").exists():
        print("  git clone https://github.com/ahmadmughees/SH17dataset ...")
        result = subprocess.run(
            ["git", "clone", "--depth", "1",
             "https://github.com/ahmadmughees/SH17dataset", str(raw_dir)],
            capture_output=True, text=True,
        )
        if result.returncode != 0:
            print(f"  ERROR: git clone failed:\n{result.stderr.strip()}")
            print("\n  MANUAL FALLBACK:")
            print(f"    git clone https://github.com/ahmadmughees/SH17dataset {raw_dir}")
            print("    OR: download ZIP from:")
            print("      https://github.com/ahmadmughees/SH17dataset/archive/refs/heads/master.zip")
            print(f"      then extract to {raw_dir}")
            return False
        print(f"  Cloned → {raw_dir}")
    else:
        print(f"  Repo already present → {raw_dir}")

    print()
    print("  [DS-01 NOTE] SH17 repo only contains labels (no images).")
    print("  Images must be downloaded separately:")
    print(f"    Option A (Pexels API): cd {raw_dir / 'data'} && python download_from_pexels.py")
    print("    Option B (Kaggle, full dataset): "
          "kaggle datasets download -d mugheesahmad/sh17-dataset-for-ppe-detection")
    print("  Image copy step will be skipped if images/ is empty.")
    print("  WARNING: SH17 has no negative classes (no_helmet etc.) --"
          " will not improve no_helmet recall on its own.")
    print()

    # Find data.yaml to read actual class names
    yaml_candidates = sorted(raw_dir.rglob("data.yaml"))
    if not yaml_candidates:
        yaml_candidates = sorted(raw_dir.rglob("*.yaml"))
    if not yaml_candidates:
        print(f"  ERROR: No data.yaml found under {raw_dir}")
        return False

    data_yaml = yaml_candidates[0]
    actual_names = _load_yaml_names(data_yaml)
    print(f"  Actual class names from '{data_yaml.relative_to(raw_dir)}': {actual_names}")

    if not actual_names:
        print("  ERROR: Could not parse class names from data.yaml.")
        return False

    name_to_nc8, ok = _validate_mapping(actual_names, SH17_CLASS_MAP, "SH17")
    if not ok:
        return False
    idx_map = {i: name_to_nc8.get(n) for i, n in enumerate(actual_names)}

    # Locate images — SH17 uses datasets/images/ or a split structure
    pre_splits = {
        sp: raw_dir / "datasets" / sp / "images"
        for sp in ("train", "val", "test")
        if (raw_dir / "datasets" / sp / "images").exists()
    }

    if pre_splits:
        print(f"  Pre-existing splits found: {list(pre_splits.keys())}")
        for sp, src_img_dir in pre_splits.items():
            src_lbl_dir = src_img_dir.parent.parent / "labels" / sp
            if not src_lbl_dir.exists():
                src_lbl_dir = src_img_dir.parent / "labels"
            dst_img = out_base / sp / "images"
            dst_lbl = out_base / sp / "labels"
            dst_img.mkdir(parents=True, exist_ok=True)
            dst_lbl.mkdir(parents=True, exist_ok=True)
            imgs = sorted(src_img_dir.glob("*.jpg")) + sorted(src_img_dir.glob("*.png"))
            for img in imgs:
                if not (dst_img / img.name).exists():
                    shutil.copy2(img, dst_img / img.name)
                lbl_src = src_lbl_dir / f"{img.stem}.txt"
                _remap_label_by_idx(lbl_src, idx_map, dst_lbl / f"{img.stem}.txt")
            print(f"  {sp}: {len(imgs)} images (pre-existing split)")
    else:
        # Flat images + labels directories — apply 70/15/15
        img_root = next(
            (p for p in [raw_dir / "datasets" / "images", raw_dir / "images"] if p.exists()),
            None,
        )
        lbl_root = next(
            (p for p in [raw_dir / "datasets" / "labels", raw_dir / "labels"] if p.exists()),
            None,
        )
        if img_root is None:
            # Last resort: any .jpg under repo
            all_imgs = sorted(raw_dir.rglob("*.jpg")) + sorted(raw_dir.rglob("*.png"))
        else:
            all_imgs = sorted(img_root.rglob("*.jpg")) + sorted(img_root.rglob("*.png"))

        if not all_imgs:
            print(f"  No images found under {raw_dir}.")
            print("  Run one of the download options above, then re-run --ds01.")
            return True

        print(f"  Found {len(all_imgs)} images — applying 70/15/15 split (seed=42).")
        random.seed(42)
        shuffled = list(all_imgs)
        random.shuffle(shuffled)
        n = len(shuffled)
        split_data = {
            "train": shuffled[:int(n * 0.70)],
            "val":   shuffled[int(n * 0.70):int(n * 0.85)],
            "test":  shuffled[int(n * 0.85):],
        }
        for sp, imgs in split_data.items():
            dst_img = out_base / sp / "images"
            dst_lbl = out_base / sp / "labels"
            dst_img.mkdir(parents=True, exist_ok=True)
            dst_lbl.mkdir(parents=True, exist_ok=True)
            for img in imgs:
                if not (dst_img / img.name).exists():
                    shutil.copy2(img, dst_img / img.name)
                if lbl_root and img_root:
                    lbl_src = lbl_root / img.relative_to(img_root).with_suffix(".txt")
                else:
                    lbl_src = img.parent.parent / "labels" / f"{img.stem}.txt"
                _remap_label_by_idx(lbl_src, idx_map, dst_lbl / f"{img.stem}.txt")
            print(f"  {sp}: {len(imgs)} images (70/15/15 split)")

    _write_dataset_yaml(
        out_base,
        "# SH17 Dataset — DOI:10.1016/j.jnlssr.2024.09.002 (J. Safety Science 2024)\n"
        "# License: CC BY-NC-SA 4.0 — research/non-commercial only",
    )
    _print_summary("DS-01 SH17", out_base)
    return True


# ──────────────────────────────────────────────────────────────────────────────
# DS-02: CHV via Roboflow
# ──────────────────────────────────────────────────────────────────────────────

def dl_chv() -> bool:
    _banner("DS-02 — CHV Dataset via Roboflow (CC BY 4.0)")
    raw_dir  = TRAINING_DIR / "chv_raw"
    out_base = TRAINING_DIR / "chv_yolo"

    if _check_ready(out_base / "train" / "images"):
        print(f"  Already exists: {out_base} — skipping.")
        _print_summary("DS-02 CHV", out_base)
        return True

    try:
        from roboflow import Roboflow  # type: ignore  # noqa: F401
    except ImportError:
        print("  ERROR: roboflow not installed.")
        print("\n  MANUAL FALLBACK:")
        print("    pip install roboflow")
        print("    python -c \"")
        print("      from roboflow import Roboflow")
        print("      rf = Roboflow(api_key=os.environ['ROBOFLOW_API_KEY'])")
        print("      rf.workspace('mohamed-traore-2ekkp')")
        print("        .project('ppe-detection-l80fg')")
        print("        .version(5)")
        print(f"        .download('yolov8', location='{raw_dir}')\"")
        return False

    from roboflow import Roboflow  # type: ignore
    print("  Downloading CHV via Roboflow API (workspace: mohamed-traore-2ekkp) ...")
    try:
        rf      = Roboflow(api_key=os.environ["ROBOFLOW_API_KEY"])
        project = rf.workspace("mohamed-traore-2ekkp").project("ppe-detection-l80fg")
        version = project.version(5)
        version.download("yolov8", location=str(raw_dir))
        print(f"  Downloaded → {raw_dir}")
    except Exception as exc:
        print(f"  ERROR: Roboflow download failed: {exc}")
        print("\n  MANUAL FALLBACK:")
        print("    Visit: https://universe.roboflow.com/mohamed-traore-2ekkp/ppe-detection-l80fg")
        print(f"    Download YOLOv8 format, extract to: {raw_dir}")
        return False

    # Locate data.yaml (Roboflow may place at root or one level down)
    data_yaml = raw_dir / "data.yaml"
    if not data_yaml.exists():
        candidates = list(raw_dir.rglob("data.yaml"))
        if not candidates:
            print(f"  ERROR: data.yaml not found in {raw_dir}")
            return False
        data_yaml = candidates[0]

    actual_names = _load_yaml_names(data_yaml)
    print(f"  Actual class names: {actual_names}")

    name_to_nc8, ok = _validate_mapping(actual_names, CHV_CLASS_MAP, "CHV")
    if not ok:
        return False
    idx_map = {i: name_to_nc8.get(n) for i, n in enumerate(actual_names)}

    # Roboflow uses train/valid/test; remap "valid" → "val"
    split_map = [("train", "train"), ("valid", "val"), ("test", "test")]
    for src_sp, dst_sp in split_map:
        src_img = raw_dir / src_sp / "images"
        src_lbl = raw_dir / src_sp / "labels"
        if not src_img.exists():
            continue
        dst_img = out_base / dst_sp / "images"
        dst_lbl = out_base / dst_sp / "labels"
        dst_img.mkdir(parents=True, exist_ok=True)
        dst_lbl.mkdir(parents=True, exist_ok=True)
        imgs = sorted(src_img.glob("*.jpg")) + sorted(src_img.glob("*.png"))
        kept_total, skip_total = 0, 0
        for img in imgs:
            # Skip zero-byte images
            if img.stat().st_size == 0:
                print(f"  WARNING: zero-byte image skipped: {img.name}")
                continue
            if not (dst_img / img.name).exists():
                shutil.copy2(img, dst_img / img.name)
            k, s = _remap_label_by_idx(
                src_lbl / f"{img.stem}.txt", idx_map, dst_lbl / f"{img.stem}.txt"
            )
            kept_total += k
            skip_total += s
        print(f"  {src_sp} → {dst_sp}: {len(imgs)} images  "
              f"({kept_total} boxes kept, {skip_total} skipped)")

    _write_dataset_yaml(
        out_base,
        "# CHV Dataset — DOI:10.1080/23311916.2024.2333209 (Tandfonline 2024)\n"
        "# License: CC BY 4.0",
    )
    _print_summary("DS-02 CHV", out_base)
    return True


# ──────────────────────────────────────────────────────────────────────────────
# DS-03: SHEL5K nc8 via HuggingFace
# ──────────────────────────────────────────────────────────────────────────────

def dl_shel5k_nc8() -> bool:
    _banner("DS-03 — SHEL5K nc8 from eval data (Kaggle: andrewmvd/hard-hat-detection, CC0-1.0)")
    shel5k_dir      = Path("data/eval/shel5k")
    annotations_dir = shel5k_dir / "annotations"
    images_dir      = shel5k_dir / "images"
    out_base        = TRAINING_DIR / "shel5k_nc8"

    if _check_ready(out_base / "train" / "images"):
        print(f"  Already exists: {out_base} — skipping.")
        _print_summary("DS-03 SHEL5K nc8", out_base)
        return True

    xml_files = sorted(annotations_dir.glob("*.xml")) if annotations_dir.exists() else []
    if not xml_files:
        print(f"  data/eval/shel5k/annotations/ not found or empty.")
        print()
        print("  MANUAL FALLBACK (requires Kaggle credentials):")
        print("    pip install kaggle")
        print("    # Place kaggle.json at ~/.kaggle/kaggle.json")
        print("    #   (Windows: %USERPROFILE%\\.kaggle\\kaggle.json)")
        print("    kaggle datasets download -d andrewmvd/hard-hat-detection \\")
        print("        --path data/eval/shel5k/ --unzip")
        print("    python tools/download_ppe_datasets.py --ds03")
        return False

    print(f"  Found {len(xml_files)} annotation XML files in {annotations_dir}")

    all_imgs = (
        sorted(images_dir.glob("*.png")) + sorted(images_dir.glob("*.jpg"))
        if images_dir.exists() else []
    )
    if not all_imgs:
        print(f"  ERROR: No images found in {images_dir}")
        return False

    print(f"  Found {len(all_imgs)} images. Applying 70/15/15 split (seed=42).")
    random.seed(42)
    shuffled = list(all_imgs)
    random.shuffle(shuffled)
    n = len(shuffled)
    split_data = {
        "train": shuffled[:int(n * 0.70)],
        "val":   shuffled[int(n * 0.70):int(n * 0.85)],
        "test":  shuffled[int(n * 0.85):],
    }

    # Pascal VOC label names for andrewmvd/hard-hat-detection
    VOC_CLASS_MAP = {
        "helmet": 2,   # → helmet
        "head":   6,   # → no_helmet (bare head = violation)
        "person": None,
    }

    import xml.etree.ElementTree as ET

    for sp, imgs in split_data.items():
        dst_img = out_base / sp / "images"
        dst_lbl = out_base / sp / "labels"
        dst_img.mkdir(parents=True, exist_ok=True)
        dst_lbl.mkdir(parents=True, exist_ok=True)
        n_img, n_annotated = 0, 0
        for img in imgs:
            if img.stat().st_size == 0:
                print(f"  WARNING: zero-byte image skipped: {img.name}")
                continue
            dst = dst_img / img.name
            if not dst.exists():
                shutil.copy2(img, dst)
            n_img += 1
            xml_path = annotations_dir / f"{img.stem}.xml"
            lines = []
            if xml_path.exists():
                try:
                    tree  = ET.parse(xml_path)
                    root  = tree.getroot()
                    size  = root.find("size")
                    img_w = int(size.find("width").text)  if size is not None else 0
                    img_h = int(size.find("height").text) if size is not None else 0
                    for obj in root.findall("object"):
                        label = obj.find("name").text.strip().lower()
                        cls   = VOC_CLASS_MAP.get(label)
                        if cls is None:
                            continue
                        bndbox = obj.find("bndbox")
                        xmin = float(bndbox.find("xmin").text)
                        ymin = float(bndbox.find("ymin").text)
                        xmax = float(bndbox.find("xmax").text)
                        ymax = float(bndbox.find("ymax").text)
                        if img_w > 0 and img_h > 0:
                            xc = max(0.0, min(1.0, (xmin + xmax) / 2 / img_w))
                            yc = max(0.0, min(1.0, (ymin + ymax) / 2 / img_h))
                            bw = max(0.0, min(1.0, (xmax - xmin) / img_w))
                            bh = max(0.0, min(1.0, (ymax - ymin) / img_h))
                            lines.append(f"{cls} {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}")
                except Exception as exc:
                    print(f"  WARNING: Failed to parse {xml_path.name}: {exc}")
            (dst_lbl / f"{img.stem}.txt").write_text("\n".join(lines), encoding="utf-8")
            if lines:
                n_annotated += 1
        print(f"  {sp}: {n_img} images  {n_annotated} with annotations")

    _write_dataset_yaml(
        out_base,
        "# SHEL5K (Kaggle: andrewmvd/hard-hat-detection, CC0-1.0)\n"
        "# Original paper: DOI:10.3390/s22062315 (Sensors 2022)\n"
        "# Class mapping: helmet→2 (helmet), head→6 (no_helmet)",
    )
    _print_summary("DS-03 SHEL5K nc8", out_base)
    return True


# ──────────────────────────────────────────────────────────────────────────────
# DS-04: Construction-PPE (Ultralytics)
# ──────────────────────────────────────────────────────────────────────────────

def dl_construction_ppe() -> bool:
    _banner("DS-04 — Construction-PPE (Ultralytics 2025, AGPL-3.0)")
    DS04_URL = ("https://github.com/ultralytics/assets/releases/download"
                "/v0.0.0/construction-ppe.zip")
    raw_dir  = TRAINING_DIR / "construction_ppe_raw"
    out_base = TRAINING_DIR / "construction_ppe_yolo"
    out_zip  = TRAINING_DIR / "construction-ppe.zip"

    if _check_ready(out_base / "train" / "images"):
        print(f"  Already exists: {out_base} — skipping.")
        _print_summary("DS-04 Construction-PPE", out_base)
        return True

    # source_dir: directory where raw extracted data lands (may change for Method 3)
    source_dir = raw_dir

    if raw_dir.exists() and any(raw_dir.iterdir()):
        print(f"  Raw data already present: {raw_dir} — skipping download.")
    else:
        print("  WARNING: AGPL-3.0 license — confirm before commercial deployment.")
        downloaded = False

        # Method 1: ultralytics safe_download (handles CDN redirect internally)
        if not downloaded:
            try:
                from ultralytics.utils.downloads import safe_download  # type: ignore
                TRAINING_DIR.mkdir(parents=True, exist_ok=True)
                safe_download(url=DS04_URL, file=str(out_zip),
                              retry=2, min_bytes=1_000_000)
                if out_zip.exists() and out_zip.stat().st_size > 1_000_000:
                    downloaded = True
                    print(f"  Method 1 (ultralytics): "
                          f"{out_zip.stat().st_size / 1024 / 1024:.1f} MB")
            except Exception as exc:
                print(f"  Method 1 (ultralytics) failed: {exc}")

        # Method 2: wget or curl via subprocess (follows redirects natively)
        if not downloaded:
            TRAINING_DIR.mkdir(parents=True, exist_ok=True)
            for tool, cmd in [
                ("wget", ["wget", "-q", "--show-progress", "-O",
                          str(out_zip), DS04_URL]),
                ("curl", ["curl", "-L", "-o", str(out_zip), DS04_URL]),
            ]:
                try:
                    res = subprocess.run(cmd, capture_output=True, timeout=300)
                    if (res.returncode == 0 and out_zip.exists()
                            and out_zip.stat().st_size > 1_000_000):
                        downloaded = True
                        print(f"  Method 2 ({tool}): "
                              f"{out_zip.stat().st_size / 1024 / 1024:.1f} MB")
                        break
                    if out_zip.exists():
                        out_zip.unlink(missing_ok=True)
                except Exception as exc:
                    print(f"  Method 2 ({tool}) failed: {exc}")

        # Method 3: Kaggle CLI (alternative source)
        if not downloaded:
            kaggle_out = TRAINING_DIR / "construction_ppe_kaggle"
            try:
                res = subprocess.run(
                    ["kaggle", "datasets", "download",
                     "-d", "ultralytics/construction-ppe",
                     "--path", str(kaggle_out), "--unzip"],
                    capture_output=True, text=True, timeout=300,
                )
                if (res.returncode == 0 and kaggle_out.exists()
                        and any(kaggle_out.iterdir())):
                    downloaded = True
                    source_dir = kaggle_out
                    print("  Method 3 (Kaggle): downloaded.")
            except Exception as exc:
                print(f"  Method 3 (Kaggle) failed: {exc}")

        if not downloaded:
            print("\n  [DS-04 BLOCKED] All download methods failed.")
            print("  Manual steps:")
            print(f"    wget -O /tmp/construction-ppe.zip '{DS04_URL}'")
            print(f"    unzip /tmp/construction-ppe.zip -d {raw_dir}/")
            print("    OR: Add to Kaggle notebook as dataset input")
            return False

        # Extract ZIP (Method 1 or 2 only — Method 3 already extracted)
        if out_zip.exists() and out_zip.stat().st_size > 1_000_000:
            actual_names_pre: list = []
            try:
                with zipfile.ZipFile(out_zip) as zf:
                    yaml_entries = [n for n in zf.namelist()
                                    if n.endswith(".yaml")]
                    if yaml_entries:
                        try:
                            import yaml as _yaml  # type: ignore
                            with zf.open(yaml_entries[0]) as yf:
                                yd = _yaml.safe_load(yf)
                                nr = yd.get("names", {})
                                actual_names_pre = (
                                    [nr[i] for i in sorted(nr)]
                                    if isinstance(nr, dict) else list(nr)
                                )
                        except Exception:
                            raw_bytes = zf.read(yaml_entries[0])
                            for line in raw_bytes.decode(
                                    "utf-8", errors="replace").split("\n"):
                                if line.strip().startswith("names:"):
                                    val = line.strip().split(":", 1)[1].strip()
                                    if val.startswith("["):
                                        actual_names_pre = [
                                            x.strip().strip("\"'")
                                            for x in val.strip("[]").split(",")
                                        ]
                                    break
                        if actual_names_pre:
                            print(f"  Actual class names in ZIP: "
                                  f"{actual_names_pre}")
                    else:
                        print("  WARNING: data.yaml not found inside ZIP.")
                    raw_dir.mkdir(parents=True, exist_ok=True)
                    print(f"  Extracting to {raw_dir} ...")
                    zf.extractall(raw_dir)
            except zipfile.BadZipFile as exc:
                print(f"  ERROR: ZIP corrupt or incomplete: {exc}")
                out_zip.unlink(missing_ok=True)
                return False
            out_zip.unlink(missing_ok=True)

    # Determine class names from extracted data.yaml
    actual_names: list = []
    yaml_files = list(source_dir.rglob("data.yaml"))
    if yaml_files:
        actual_names = _load_yaml_names(yaml_files[0])
        if actual_names:
            print(f"  Class names (extracted data.yaml): {actual_names}")

    # Build remap
    if actual_names:
        name_to_nc8, ok = _validate_mapping(
            actual_names, CONSTRUCTION_PPE_CLASS_MAP, "ConstructionPPE"
        )
        if not ok:
            return False
        idx_map = {i: name_to_nc8.get(n) for i, n in enumerate(actual_names)}
    else:
        print("  WARNING: Could not determine class names — labels copied as-is.")
        idx_map = {}

    # Copy + remap splits (train/valid/val/test)
    split_map = [("train", "train"), ("valid", "val"), ("val", "val"),
                 ("test", "test")]
    processed_dst: set = set()
    for src_sp, dst_sp in split_map:
        if dst_sp in processed_dst:
            continue
        candidates = list(source_dir.rglob(f"{src_sp}/images"))
        if not candidates:
            continue
        src_img = candidates[0]
        src_lbl = src_img.parent.parent / "labels" / src_sp
        if not src_lbl.exists():
            src_lbl = src_img.parent / "labels"
        dst_img = out_base / dst_sp / "images"
        dst_lbl = out_base / dst_sp / "labels"
        dst_img.mkdir(parents=True, exist_ok=True)
        dst_lbl.mkdir(parents=True, exist_ok=True)
        imgs = sorted(src_img.glob("*.jpg")) + sorted(src_img.glob("*.png"))
        kept_total, skip_total = 0, 0
        for img in imgs:
            if img.stat().st_size == 0:
                print(f"  WARNING: zero-byte image skipped: {img.name}")
                continue
            if not (dst_img / img.name).exists():
                shutil.copy2(img, dst_img / img.name)
            lbl_src = src_lbl / f"{img.stem}.txt"
            if idx_map:
                k, s = _remap_label_by_idx(
                    lbl_src, idx_map, dst_lbl / f"{img.stem}.txt")
                kept_total += k
                skip_total += s
            elif lbl_src.exists():
                shutil.copy2(lbl_src, dst_lbl / f"{img.stem}.txt")
        processed_dst.add(dst_sp)
        print(f"  {src_sp} → {dst_sp}: {len(imgs)} images  "
              f"({kept_total} boxes kept, {skip_total} skipped)")

    if not processed_dst:
        print(f"  ERROR: No split dirs found under {source_dir}")
        print(f"  Contents: {[p.name for p in source_dir.iterdir()]}")
        return False

    _write_dataset_yaml(
        out_base,
        "# Construction-PPE — Ultralytics 2025\n"
        "# License: AGPL-3.0 — WARNING: requires open-sourcing derivative works",
    )
    _print_summary("DS-04 Construction-PPE", out_base)
    return True


# ──────────────────────────────────────────────────────────────────────────────
# merge_yaml
# ──────────────────────────────────────────────────────────────────────────────

def merge_yaml() -> None:
    _banner("Generating merged_ppe.yaml")
    ds_dirs = {
        "sh17_yolo":             TRAINING_DIR / "sh17_yolo",
        "chv_yolo":              TRAINING_DIR / "chv_yolo",
        "shel5k_nc8":            TRAINING_DIR / "shel5k_nc8",
        "construction_ppe_yolo": TRAINING_DIR / "construction_ppe_yolo",
    }
    present: list = []
    total_train = 0
    for name, path in ds_dirs.items():
        train_img = path / "train" / "images"
        if train_img.exists():
            count = len(list(train_img.glob("*.*")))
            if count > 0:
                present.append((name, count))
                total_train += count

    if not present:
        print("  No datasets found on disk. Run --all or --ds0X to download first.")
        return

    train_lines = "\n".join(f"  - {n}/train/images" for n, _ in present)
    val_lines   = "\n".join(f"  - {n}/val/images"   for n, _ in present)
    ds_list     = ", ".join(n for n, _ in present)

    merged = (
        "# Merged PPE Training Dataset\n"
        "# Generated by tools/download_ppe_datasets.py\n"
        f"# Datasets included: {ds_list}\n"
        f"# Total train images: {total_train}\n"
        "# nc=8: matches yolo26s_PPE_01.onnx\n"
        "\n"
        f"path: {TRAINING_DIR.resolve().as_posix()}\n"
        f"train:\n{train_lines}\n"
        f"val:\n{val_lines}\n"
        "nc: 8\n"
        f"names: {PPE_NC8_NAMES}\n"
    )
    out = TRAINING_DIR / "merged_ppe.yaml"
    out.write_text(merged, encoding="utf-8")
    print(f"  Written: {out}")
    print(f"  Datasets ({len(present)}):")
    for name, count in present:
        print(f"    {name}: {count:6d} train images")
    print(f"  Total: {total_train} train images")


# ──────────────────────────────────────────────────────────────────────────────
# print_stats
# ──────────────────────────────────────────────────────────────────────────────

def print_stats() -> None:
    _banner("PPE Training Dataset Stats")
    ds_info = [
        ("DS-01 SH17",             TRAINING_DIR / "sh17_yolo"),
        ("DS-02 CHV",              TRAINING_DIR / "chv_yolo"),
        ("DS-03 SHEL5K nc8",       TRAINING_DIR / "shel5k_nc8"),
        ("DS-04 Construction-PPE", TRAINING_DIR / "construction_ppe_yolo"),
    ]
    any_found = False
    for name, path in ds_info:
        if path.exists() and any(path.rglob("*.jpg")):
            _print_summary(name, path)
            any_found = True
        else:
            print(f"\n  {name}: NOT FOUND at {path}")
    if not any_found:
        print("\n  No training datasets found. Run --all to download.")


# ──────────────────────────────────────────────────────────────────────────────
# Kaggle setup instructions
# ──────────────────────────────────────────────────────────────────────────────

def print_kaggle_setup_instructions() -> None:
    _banner("Kaggle Notebook Dataset Setup")
    print("""
Add these datasets in Kaggle UI (Settings -> Add Data) BEFORE running cells:

1. SH17:             mugheesahmad/sh17-dataset-for-ppe-detection
   Path in notebook: /kaggle/input/sh17-dataset-for-ppe-detection/
   NOTE: SH17 has no negative classes -- will not improve no_helmet recall.

2. SHEL5K:           andrewmvd/hard-hat-detection
   Path in notebook: /kaggle/input/hard-hat-detection/

3. Construction-PPE: Download inline in notebook Cell 2:
     !wget -q -O /tmp/ppe.zip \\
       'https://github.com/ultralytics/assets/releases/download/v0.0.0/construction-ppe.zip'
     !unzip -q /tmp/ppe.zip -d /kaggle/working/construction_ppe/

4. CHV (Roboflow):   Download inline in notebook Cell 2:
     !pip install roboflow -q
     from roboflow import Roboflow
     rf = Roboflow(api_key=os.environ["ROBOFLOW_API_KEY"])
     rf.workspace("mohamed-traore-2ekkp").project("ppe-detection-l80fg").version(5).download(
         "yolov8", location="/kaggle/working/chv_raw")
""")


# ──────────────────────────────────────────────────────────────────────────────
# Main
# ──────────────────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(
        description="PPE Dataset Download Pipeline — DS-01 to DS-04 (nc=8)",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument("--all",        action="store_true",
                        help="Run DS-01 to DS-04 in order then generate merged_ppe.yaml")
    parser.add_argument("--ds01",       action="store_true",
                        help="DS-01: SH17 Dataset (git clone)")
    parser.add_argument("--ds02",       action="store_true",
                        help="DS-02: CHV Dataset (Roboflow API)")
    parser.add_argument("--ds03",       action="store_true",
                        help="DS-03: SHEL5K nc8 (Kaggle eval data)")
    parser.add_argument("--ds04",       action="store_true",
                        help="DS-04: Construction-PPE (Ultralytics)")
    parser.add_argument("--merge-only",    action="store_true",
                        help="Regenerate merged_ppe.yaml from existing datasets (no download)")
    parser.add_argument("--stats",         action="store_true",
                        help="Print class distribution for all present datasets")
    parser.add_argument("--kaggle-setup",  action="store_true",
                        help="Print Kaggle notebook dataset setup instructions")
    args = parser.parse_args()

    if not any(vars(args).values()):
        parser.print_help()
        sys.exit(0)

    TRAINING_DIR.mkdir(parents=True, exist_ok=True)

    results: dict = {}
    if args.all or args.ds01:
        results["DS-01 SH17"] = dl_sh17()
    if args.all or args.ds02:
        results["DS-02 CHV"] = dl_chv()
    if args.all or args.ds03:
        results["DS-03 SHEL5K nc8"] = dl_shel5k_nc8()
    if args.all or args.ds04:
        results["DS-04 Construction-PPE"] = dl_construction_ppe()

    if args.all or args.merge_only:
        merge_yaml()

    if args.stats:
        print_stats()

    if args.kaggle_setup:
        print_kaggle_setup_instructions()

    if results:
        _banner("Run Summary")
        for ds, ok in results.items():
            icon = "✓" if ok else "✗"
            note = "OK" if ok else "BLOCKED — see manual steps above"
            print(f"  {icon} {ds}: {note}")
        failed = [ds for ds, ok in results.items() if not ok]
        if failed:
            print(f"\n  {len(failed)} dataset(s) need manual action. Run --stats after fixing.")
        else:
            print("\n  All datasets ready. Run --stats to verify.")
        print()


if __name__ == "__main__":
    main()
