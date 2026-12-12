#!/usr/bin/env python3
"""
Sprint v2.3 — PPE Model Comparison: PPE_01 vs PPE_02

Layer 1: SHEL5K 750 test images — 4 runs: 2 models × {no_clahe, clahe}
Layer 2: per-frame video evaluation comparing FPS and detection counts

Usage:
  python tools/evaluate_ppe_comparison.py --report
  python tools/evaluate_ppe_comparison.py --models PPE_01 PPE_02 --clahe
  python tools/evaluate_ppe_comparison.py --layer2 --video data/videos/Production.mp4
"""
import argparse
import json
import shutil
import sys
import time
from pathlib import Path

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

try:
    import cv2
    from ultralytics import YOLO
except ImportError as e:
    print(f"ERROR: Missing dependency: {e}")
    sys.exit(1)

# ── Constants ──────────────────────────────────────────────────────────────────

MODELS = {
    "PPE_01": ROOT / "ai_engine/models/yolo26s_PPE_01.onnx",
    "PPE_02": ROOT / "ai_engine/models/yolo26s_PPE_02.onnx",
    "PPE_03": ROOT / "ai_engine/models/yolo26s_PPE_03.onnx",
}

DATASET     = ROOT / "data/eval/shel5k_yolo"
CLAHE_TMP   = ROOT / "data/eval/shel5k_yolo_clahe_tmp"
RESULTS_DIR = ROOT / "results"

TARGET_CLASSES = [2, 6]  # helmet + no_helmet
CLASS_NAMES = {
    0: "glove", 1: "goggles", 2: "helmet",    3: "mask",
    4: "no_glove", 5: "no_goggles", 6: "no_helmet", 7: "no_mask",
}

CONF       = 0.25   # production PPE conf (from DAILY_STATUS)
N_IMAGES   = 750    # SHEL5K test split (seed=42, 70/15/15)

CLAHE_CLIP = 2.0
CLAHE_TILE = (8, 8)


# ── CLAHE helpers ──────────────────────────────────────────────────────────────

def clahe_preprocess(img_bgr):
    """Apply CLAHE to Y channel of YCrCb (2-line core)."""
    ycrcb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2YCrCb)
    ycrcb[:, :, 0] = cv2.createCLAHE(
        clipLimit=CLAHE_CLIP, tileGridSize=CLAHE_TILE
    ).apply(ycrcb[:, :, 0])
    return cv2.cvtColor(ycrcb, cv2.COLOR_YCrCb2BGR)


def preprocess_dataset(src_img_dir: Path, src_lbl_dir: Path, dst_dir: Path) -> int:
    """
    Apply CLAHE to all images in src_img_dir → dst_dir/images/.
    Copy matching .txt labels → dst_dir/labels/.
    Returns number of images processed.
    """
    dst_img = dst_dir / "images"
    dst_lbl = dst_dir / "labels"
    dst_img.mkdir(parents=True, exist_ok=True)
    dst_lbl.mkdir(parents=True, exist_ok=True)

    exts = {".jpg", ".jpeg", ".png"}
    img_files = sorted(p for p in src_img_dir.iterdir() if p.suffix.lower() in exts)
    n = 0
    for src_p in img_files:
        img = cv2.imread(str(src_p))
        if img is None:
            continue
        cv2.imwrite(str(dst_img / src_p.name), clahe_preprocess(img))
        lbl_src = src_lbl_dir / (src_p.stem + ".txt")
        lbl_dst = dst_lbl / lbl_src.name
        if lbl_src.exists():
            shutil.copy2(lbl_src, lbl_dst)
        else:
            lbl_dst.write_text("")  # background image — empty label
        n += 1
    return n


def build_clahe_yaml(dst_dir: Path) -> Path:
    """Write a dataset.yaml for the CLAHE-preprocessed temp dir."""
    import yaml  # pyyaml is an ultralytics dep — always available
    content = {
        "path":  str(dst_dir.resolve()),
        "train": "images",
        "val":   "images",
        "test":  "images",
        "nc":    8,
        "names": list(CLASS_NAMES.values()),
    }
    yaml_path = dst_dir / "dataset.yaml"
    with open(yaml_path, "w") as f:
        yaml.dump(content, f, default_flow_style=False, allow_unicode=True)
    return yaml_path


# ── Per-class AP extraction ────────────────────────────────────────────────────

def extract_per_class_ap50(metrics) -> dict:
    """Safe extraction of helmet/no_helmet AP@50 from compacted ap_class_index."""
    result = {"helmet": 0.0, "no_helmet": 0.0}
    ap50_arr = getattr(metrics.box, "ap50", None)
    if ap50_arr is None:
        return result
    ap_cls_idx = getattr(metrics.box, "ap_class_index", None)
    for tc, name in ((2, "helmet"), (6, "no_helmet")):
        if ap_cls_idx is not None:
            pos = [i for i, c in enumerate(ap_cls_idx) if int(c) == tc]
            if pos:
                result[name] = round(float(ap50_arr[pos[0]]), 4)
        elif tc < len(ap50_arr):
            result[name] = round(float(ap50_arr[tc]), 4)
    return result


# ── Layer 1: SHEL5K model.val() ───────────────────────────────────────────────

def run_layer1(model_name: str, use_clahe: bool = False) -> dict:
    label = f"{model_name} {'+ CLAHE' if use_clahe else '(no CLAHE)'}"
    print(f"\n{'═'*64}")
    print(f"  Layer 1: {label}")
    print(f"{'─'*64}")

    model_path = MODELS[model_name]
    if not model_path.exists():
        print(f"  [MISS] Model not found: {model_path}")
        return {}

    if use_clahe:
        src_img = DATASET / "test/images"
        src_lbl = DATASET / "test/labels"
        if not src_img.exists():
            print(f"  [MISS] Test images not found: {src_img}")
            return {}
        # Clear stale images from previous CLAHE runs to avoid val running on wrong set
        import shutil as _shutil
        if CLAHE_TMP.exists():
            _shutil.rmtree(CLAHE_TMP)
        print(f"  [CLAHE] Preprocessing {N_IMAGES} images → {CLAHE_TMP.name}/")
        n = preprocess_dataset(src_img, src_lbl, CLAHE_TMP)
        print(f"  [CLAHE] Done: {n} images written")
        yaml_path = build_clahe_yaml(CLAHE_TMP)
    else:
        yaml_path = DATASET / "dataset.yaml"
        if not yaml_path.exists():
            print(f"  [MISS] Dataset YAML not found: {yaml_path}")
            return {}

    model = YOLO(str(model_path))

    print(f"  Running .val()  conf={CONF}  batch=1  device=cpu")
    t0 = time.time()
    try:
        metrics = model.val(
            data=str(yaml_path),
            split="test",
            conf=CONF,
            batch=1,
            device="cpu",
            workers=0,
            project=str(RESULTS_DIR),
            name=f"ppe_cmp_{model_name}_{'clahe' if use_clahe else 'raw'}",
            exist_ok=True,
            verbose=False,
            # NOTE: YOLO26 NMS-free — do NOT pass iou_threshold
        )
    except Exception as exc:
        print(f"  ERROR during .val(): {exc}")
        import traceback
        traceback.print_exc()
        return {}

    elapsed = time.time() - t0
    fps = N_IMAGES / elapsed if elapsed > 0 else 0.0
    p   = float(metrics.box.mp)
    r   = float(metrics.box.mr)
    f1  = 2 * p * r / (p + r) if (p + r) > 0 else 0.0

    per_class = extract_per_class_ap50(metrics)

    result = {
        "model":     model_name,
        "clahe":     use_clahe,
        "mAP50":     round(float(metrics.box.map50), 4),
        "mAP5095":   round(float(metrics.box.map),   4),
        "precision": round(p, 4),
        "recall":    round(r, 4),
        "f1":        round(f1, 4),
        "per_class": per_class,
        "fps":       round(fps, 1),
        "elapsed_s": round(elapsed, 1),
    }

    print(f"\n  mAP@50={result['mAP50']:.4f}  mAP@50-95={result['mAP5095']:.4f}")
    print(f"  P={result['precision']:.4f}  R={result['recall']:.4f}  F1={result['f1']:.4f}")
    print(f"  helmet AP@50={per_class['helmet']:.4f}  no_helmet AP@50={per_class['no_helmet']:.4f}")
    print(f"  FPS={result['fps']:.1f}  ({result['elapsed_s']}s)")

    return result


# ── Layer 2: per-frame video comparison ───────────────────────────────────────

def run_layer2(model_name: str, video_path: Path, use_clahe: bool = False) -> dict:
    label = f"{model_name} {'+ CLAHE' if use_clahe else ''}"
    print(f"\n  [{label}] Opening: {video_path.name}")

    model = YOLO(str(MODELS[model_name]))

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        print(f"  ERROR: Cannot open video: {video_path}")
        return {}

    fps_video = cap.get(cv2.CAP_PROP_FPS) or 25.0
    n_total   = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    duration  = n_total / fps_video

    n_processed     = 0
    n_dets          = 0
    helmet_frames   = 0
    no_helmet_frames = 0
    conf_sum        = 0.0

    t0 = time.time()
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if use_clahe:
            frame = clahe_preprocess(frame)
        res = model.predict(frame, conf=CONF, imgsz=640, device="cpu", verbose=False)
        if res and res[0].boxes is not None:
            for box in res[0].boxes:
                cls_id = int(box.cls[0].item())
                score  = float(box.conf[0].item())
                conf_sum += score
                n_dets += 1
                if cls_id == 2:
                    helmet_frames += 1
                elif cls_id == 6:
                    no_helmet_frames += 1
        n_processed += 1
        if n_processed % 500 == 0:
            pct = n_processed * 100 // max(n_total, 1)
            print(f"    {pct}%  ({n_processed}/{n_total})", flush=True)
    cap.release()

    elapsed = time.time() - t0
    fps_inf = n_processed / elapsed if elapsed > 0 else 0.0

    return {
        "model":                 model_name,
        "clahe":                 use_clahe,
        "video":                 video_path.name,
        "duration_s":            round(duration, 1),
        "n_frames":              n_processed,
        "fps_inference":         round(fps_inf, 1),
        "ms_per_frame":          round(elapsed / n_processed * 1000, 1) if n_processed else 0,
        "helmet_detections":     helmet_frames,
        "no_helmet_detections":  no_helmet_frames,
        "total_detections":      n_dets,
        "avg_conf":              round(conf_sum / n_dets, 4) if n_dets else 0.0,
        "elapsed_s":             round(elapsed, 1),
    }


# ── Output formatting ──────────────────────────────────────────────────────────

_COL = (
    f"{'Model':<8}  {'CLAHE':<5}  {'mAP@50':>7}  {'mAP@50-95':>9}  "
    f"{'Precision':>9}  {'Recall':>7}  {'F1':>7}  "
    f"{'helmet AP':>9}  {'no_hel AP':>9}  {'FPS':>5}"
)
_SEP = "─" * len(_COL)
_EQ  = "═" * len(_COL)


def print_layer1_table(results: list) -> None:
    valid = [r for r in results if r]
    if not valid:
        return
    print(f"\n{_EQ}")
    models_str = " vs ".join(sorted({r["model"] for r in valid}))
    print(f"  Layer 1 — {models_str} (SHEL5K 750 test images, conf=0.25)")
    print(f"  {_SEP}")
    print(f"  {_COL}")
    print(f"  {_SEP}")
    for r in valid:
        row = (
            f"{r['model']:<8}  {'Yes' if r['clahe'] else 'No':<5}  "
            f"{r['mAP50']*100:>6.2f}%  {r['mAP5095']*100:>8.2f}%  "
            f"{r['precision']*100:>8.2f}%  {r['recall']*100:>6.2f}%  "
            f"{r['f1']*100:>6.2f}%  "
            f"{r['per_class']['helmet']*100:>8.2f}%  "
            f"{r['per_class']['no_helmet']*100:>8.2f}%  "
            f"{r['fps']:>4.1f}"
        )
        print(f"  {row}")
    print(f"  {_EQ}\n")


def print_layer2_table(results: list) -> None:
    valid = [r for r in results if r]
    if not valid:
        return
    w = 72
    print(f"\n{'═'*w}")
    print("  Layer 2 — Video inference comparison")
    print(f"  {'─'*w}")
    print(f"  {'Model':<8}  {'CLAHE':<5}  {'FPS':>5}  {'ms/f':>5}  "
          f"{'helmet':>7}  {'no_hel':>7}  {'avg_conf':>8}")
    print(f"  {'─'*w}")
    for r in valid:
        print(
            f"  {r['model']:<8}  {'Yes' if r['clahe'] else 'No':<5}  "
            f"{r['fps_inference']:>5.1f}  {r['ms_per_frame']:>5.0f}  "
            f"{r['helmet_detections']:>7}  {r['no_helmet_detections']:>7}  "
            f"{r['avg_conf']:>8.4f}"
        )
    print(f"  {'═'*w}\n")


def save_report(results: list, tag: str) -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out = RESULTS_DIR / f"ppe_comparison_{tag}.json"
    with open(out, "w") as f:
        json.dump(results, f, indent=2)
    print(f"  Saved → {out}")


def update_report(results: list, report_path: Path) -> None:
    """Populate Table 7 ⏳ rows in mAP_report_Q1.md with actual Layer 1 results."""
    content = report_path.read_text(encoding="utf-8")

    table7_rows = []
    for r in results:
        clahe_str = "Yes" if r["clahe"] else "No"
        row = (
            f"| {r['model']:<8} | {clahe_str:<5} "
            f"| {r['mAP50']*100:>5.2f}% "
            f"| {r['mAP5095']*100:>8.2f}% "
            f"| {r['precision']*100:>8.2f}% "
            f"| {r['recall']*100:>5.2f}% "
            f"| {r['f1']*100:>4.2f}% "
            f"| {r['per_class']['helmet']*100:>10.2f}% "
            f"| {r['per_class']['no_helmet']*100:>14.2f}% "
            f"| {r['fps']:>3.1f} |"
        )
        table7_rows.append(row)

    lines = content.split("\n")
    new_lines = []
    in_table7 = False
    row_idx = 0
    for line in lines:
        if "## Table 7" in line:
            in_table7 = True
        if in_table7 and "## Table 8" in line:
            in_table7 = False
        if in_table7 and "⏳" in line and row_idx < len(table7_rows):
            new_lines.append(table7_rows[row_idx])
            row_idx += 1
            continue
        new_lines.append(line)

    report_path.write_text("\n".join(new_lines), encoding="utf-8")
    print(f"  Updated Table 7 in {report_path}")


# ── CLI ────────────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(
        description="PPE_01 vs PPE_02 — Layer 1 (SHEL5K) + Layer 2 (video)"
    )
    parser.add_argument("--report", action="store_true",
                        help="Run all 4 layer1 combinations (2 models × CLAHE/no-CLAHE) + save")
    parser.add_argument("--models", nargs="+", default=list(MODELS.keys()),
                        choices=list(MODELS.keys()),
                        help="Models to include (default: all)")
    parser.add_argument("--clahe", action="store_true",
                        help="Also run CLAHE variants of each model")
    parser.add_argument("--layer2", action="store_true",
                        help="Run Layer 2 per-frame video evaluation")
    parser.add_argument("--video", default=None,
                        help="Video path for --layer2")
    parser.add_argument("--update-report", action="store_true",
                        help="Populate Table 7 in results/mAP_report_Q1.md with results")
    args = parser.parse_args()

    # ── Layer 2 mode ──
    if args.layer2:
        if not args.video:
            print("ERROR: --layer2 requires --video PATH")
            sys.exit(1)
        video_path = Path(args.video)
        if not video_path.exists():
            print(f"[SKIP] Video not found: {video_path}")
            print("Layer 2 evaluation requires Production.mp4 at data/videos/Production.mp4")
            print("Place video file and re-run.")
            sys.exit(0)

        l2_results = []
        for m in args.models:
            l2_results.append(run_layer2(m, video_path, use_clahe=False))
            if args.clahe:
                l2_results.append(run_layer2(m, video_path, use_clahe=True))
        print_layer2_table(l2_results)
        save_report([r for r in l2_results if r], "layer2")
        return

    # ── Layer 1 mode ──
    if args.report:
        runs = [(m, c) for m in args.models for c in (False, True)]
    else:
        runs = []
        for m in args.models:
            runs.append((m, False))
            if args.clahe:
                runs.append((m, True))

    l1_results = [run_layer1(m, c) for m, c in runs]
    valid = [r for r in l1_results if r]
    print_layer1_table(valid)
    if args.report:
        save_report(valid, "layer1")
    if args.update_report and valid:
        rpt = RESULTS_DIR / "mAP_report_Q1.md"
        if rpt.exists():
            update_report(valid, rpt)
        else:
            print(f"  [WARN] Report not found: {rpt}")


if __name__ == "__main__":
    main()
