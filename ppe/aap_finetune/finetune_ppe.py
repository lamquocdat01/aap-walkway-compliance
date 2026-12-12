#!/usr/bin/env python3
"""
PPE Fine-tune Pipeline -- FT-01 / FT-02 / FT-03

FT-01: CCTV-specific augmentation config (perspective, blur, copy_paste)
FT-02: Transfer-learning from yolo26s_PPE_01.pt (freeze backbone, AdamW)
FT-03: Confidence calibration via --calibrate flag

Usage:
    python tools/finetune_ppe.py --data data/training/merged_ppe.yaml --epochs 30 --device 0
    python tools/finetune_ppe.py --data data/training/merged_ppe.yaml --epochs 30 --device cpu
    python tools/finetune_ppe.py --dry-run --data data/training/merged_ppe.yaml
    python tools/finetune_ppe.py --calibrate --model ai_engine/models/yolo26s_PPE_02.pt
"""

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).parent.parent

# ──────────────────────────────────────────────────────────────────────────────
# Baseline reference (Sprint v2.2 HelmetChecker Layer 1 results)
# Source: docs/DAILY_STATUS.md, results/mAP_report_Q1.md
# ──────────────────────────────────────────────────────────────────────────────
BASELINE = {
    "model":     "yolo26s_PPE_01.onnx",
    "nc":        8,
    "dataset":   "SHEL5K (DOI:10.3390/s22062315)",
    "mAP50":     0.6971,
    "precision": 0.8623,   # conf=0.25
    "recall":    0.5180,   # conf=0.25
    "f1":        0.6472,
    "conf_prod": 0.25,
    "fps_cpu":   8.0,
    "classes": {
        2: {"name": "helmet",    "AP50": 0.7002},
        6: {"name": "no_helmet", "AP50": 0.6939},
    },
}

DEFAULT_BASE_PT    = ROOT / "ai_engine/models/yolo26s_PPE_01.pt"
DEFAULT_BASE_ONNX  = ROOT / "ai_engine/models/yolo26s_PPE_01.onnx"
DEFAULT_OUTPUT_PT  = ROOT / "ai_engine/models/yolo26s_PPE_02.pt"
DEFAULT_EVAL_DATA  = ROOT / "data/eval/shel5k_yolo/dataset.yaml"
SETTINGS_PY        = ROOT / "ai_engine/config/settings.py"

# ──────────────────────────────────────────────────────────────────────────────
# Helpers
# ──────────────────────────────────────────────────────────────────────────────

def _banner(msg: str) -> None:
    print(f"\n{'='*60}")
    print(f"  {msg}")
    print(f"{'='*60}")


def _find_base_model() -> "Path | None":
    """
    Locate the base .pt model for training.
    .pt is required — .onnx cannot be used for training.
    """
    if DEFAULT_BASE_PT.exists():
        return DEFAULT_BASE_PT
    if DEFAULT_BASE_ONNX.exists():
        print("[ERROR] yolo26s_PPE_01.pt not found. ONNX cannot be used for training.")
        print("Options:")
        print("  A) Copy original .pt from Kaggle training output:")
        print("       cp /kaggle/working/yolo26s_PPE_01.pt ai_engine/models/yolo26s_PPE_01.pt")
        print("  B) Re-train from scratch:")
        print("       python tools/finetune_ppe.py --base yolov8s.pt --data ...")
        return None
    print("[ERROR] No base model found.")
    print(f"  Expected: {DEFAULT_BASE_PT}")
    print("  Download the original PPE model or use --base to specify a model path.")
    return None


def _validate_data_yaml(yaml_path: Path) -> bool:
    """Check data yaml exists and print split image counts."""
    if not yaml_path.exists():
        print(f"[ERROR] Data yaml not found: {yaml_path}")
        print("  Run first: python tools/download_ppe_datasets.py --all")
        return False

    print(f"  Data yaml: {yaml_path}")
    try:
        import yaml  # type: ignore
        with open(yaml_path, encoding="utf-8") as f:
            data = yaml.safe_load(f)
    except ImportError:
        print("  (PyYAML not installed — skipping dataset stats)")
        return True

    base = Path(data.get("path", yaml_path.parent))
    for split in ("train", "val", "test"):
        rel = data.get(split, f"{split}/images")
        if isinstance(rel, list):
            # multi-path merged yaml
            total = 0
            for r in rel:
                p = base / r
                if p.exists():
                    total += len(list(p.glob("*.jpg"))) + len(list(p.glob("*.png")))
            print(f"  {split:5s}: {total} images (merged)")
        else:
            p = base / rel
            if p.exists():
                n = len(list(p.glob("*.jpg"))) + len(list(p.glob("*.png")))
                print(f"  {split:5s}: {n} images")
            else:
                print(f"  {split:5s}: (path not found: {p})")
    return True


def _print_comparison(new_map50: float, new_precision: float,
                       new_recall: float, new_f1: float) -> None:
    """Print baseline vs new metrics side-by-side."""
    print("\n  Metric        Baseline    New         Delta")
    print("  " + "-" * 50)
    metrics = [
        ("mAP@50",    BASELINE["mAP50"],     new_map50),
        ("Precision",  BASELINE["precision"], new_precision),
        ("Recall",     BASELINE["recall"],    new_recall),
        ("F1",         BASELINE["f1"],        new_f1),
    ]
    for name, base, new in metrics:
        delta = new - base
        arrow = "+" if delta >= 0 else ""
        print(f"  {name:<12s}  {base:.4f}      {new:.4f}      {arrow}{delta:.4f}")


# ──────────────────────────────────────────────────────────────────────────────
# FT-01 + FT-02: Training
# ──────────────────────────────────────────────────────────────────────────────

def run_training(args: argparse.Namespace) -> None:
    _banner("FT-01/02 -- PPE Fine-tune (CCTV augmentation + transfer learning)")

    # Resolve base model
    base_model = Path(args.base) if args.base else _find_base_model()
    if base_model is None:
        sys.exit(1)
    if not base_model.exists():
        print(f"[ERROR] Base model not found: {base_model}")
        sys.exit(1)
    print(f"  Base model : {base_model}")

    # Validate data yaml
    data_yaml = Path(args.data)
    print(f"\n  Validating dataset ...")
    if not _validate_data_yaml(data_yaml):
        sys.exit(1)

    # Build training config
    train_args = dict(
        data         = str(data_yaml),
        epochs       = args.epochs,
        imgsz        = 640,
        batch        = args.batch,
        lr0          = 0.001,
        lrf          = 0.01,
        freeze       = 10,          # freeze backbone, train head only (FT-02)
        optimizer    = "AdamW",
        momentum     = 0.937,
        weight_decay = 0.0005,
        # CCTV-specific augmentation (FT-01)
        perspective  = 0.4,         # overhead camera angles
        degrees      = 10,
        flipud       = 0.1,
        fliplr       = 0.5,
        hsv_h        = 0.015,
        hsv_s        = 0.7,
        hsv_v        = 0.7,         # low-light variation
        blur         = 2.5,         # motion blur for CCTV
        mosaic       = 1.0,
        copy_paste   = 0.4,         # occlusion simulation
        plots        = True,
        project      = "runs/ppe_finetune",
        name         = args.run_name,
        exist_ok     = True,
        device       = args.device,
    )

    print(f"\n  Training config:")
    print(f"    model    : {base_model.name}")
    print(f"    epochs   : {train_args['epochs']}")
    print(f"    batch    : {train_args['batch']}")
    print(f"    device   : {train_args['device']}")
    print(f"    freeze   : {train_args['freeze']} layers (backbone frozen)")
    print(f"    optimizer: {train_args['optimizer']}, lr0={train_args['lr0']}")
    print(f"    run      : {train_args['project']}/{train_args['name']}")
    print(f"    augment  : perspective={train_args['perspective']}, "
          f"blur={train_args['blur']}, copy_paste={train_args['copy_paste']}")

    if args.dry_run:
        print("\n  [DRY RUN] Config validated. No training performed.")
        print("  Remove --dry-run to start training.")
        print(f"\n  Estimated GPU: ~12h on Kaggle P100 for {args.epochs} epochs.")
        print("  Recommended: run in notebooks/kaggle_ppe_finetune.ipynb")
        return

    try:
        from ultralytics import YOLO  # type: ignore
    except ImportError:
        print("[ERROR] ultralytics not installed.")
        print("  pip install ultralytics>=8.3.0")
        sys.exit(1)

    print(f"\n  Starting training ...")
    model = YOLO(str(base_model))
    results = model.train(**train_args)

    # Parse metrics from training result
    try:
        new_map50     = float(results.results_dict.get("metrics/mAP50(B)", 0))
        new_precision = float(results.results_dict.get("metrics/precision(B)", 0))
        new_recall    = float(results.results_dict.get("metrics/recall(B)", 0))
        f1            = (2 * new_precision * new_recall / (new_precision + new_recall)
                         if (new_precision + new_recall) > 0 else 0.0)
    except Exception:
        new_map50 = new_precision = new_recall = f1 = 0.0

    # Copy best.pt to ai_engine/models/
    run_dir = ROOT / "runs/ppe_finetune" / args.run_name
    best_pt = run_dir / "weights" / "best.pt"
    if best_pt.exists():
        import shutil
        shutil.copy2(best_pt, DEFAULT_OUTPUT_PT)
        print(f"\n  Saved: {DEFAULT_OUTPUT_PT}")
    else:
        print(f"\n  [WARNING] best.pt not found at {best_pt}")
        print(f"  Copy manually: cp {best_pt} {DEFAULT_OUTPUT_PT}")

    _banner("Training complete -- Results vs Baseline")
    _print_comparison(new_map50, new_precision, new_recall, f1)

    print(f"\n  Next step — calibrate confidence threshold:")
    print(f"    python tools/finetune_ppe.py --calibrate --model {DEFAULT_OUTPUT_PT}")


# ──────────────────────────────────────────────────────────────────────────────
# FT-03: Confidence calibration (inline sweep -- threshold_analysis.py
#         does not support --model flag, so logic is adapted here)
# ──────────────────────────────────────────────────────────────────────────────

def _sweep_conf(model_path: Path, dataset: Path, steps: int = 12) -> list:
    """
    Sweep confidence threshold and return rows sorted by conf.
    Adapted from tools/threshold_analysis.py sweep() — same logic,
    parameterised model path.
    """
    from ultralytics import YOLO  # type: ignore

    conf_min, conf_max = 0.05, 0.90
    step_size = (conf_max - conf_min) / (steps - 1)
    conf_values = [round(conf_min + i * step_size, 3) for i in range(steps)]

    model = YOLO(str(model_path))
    rows = []

    print(f"\n  {'conf':>6}  {'mAP50':>7}  {'P':>7}  {'R':>7}  {'F1':>7}")
    print(f"  {'─'*6}  {'─'*7}  {'─'*7}  {'─'*7}  {'─'*7}")

    for conf in conf_values:
        try:
            metrics = model.val(
                data=str(dataset),
                conf=conf,
                imgsz=640,
                batch=16,
                device="cpu",
                workers=4,
                project=str(ROOT / "results"),
                name="ppe_calibration_sweep",
                exist_ok=True,
                verbose=False,
                # NOTE: YOLO26 NMS-free -- no iou_threshold
            )
            p     = float(metrics.box.mp)
            r     = float(metrics.box.mr)
            map50 = float(metrics.box.map50)
            f1    = 2 * p * r / (p + r) if (p + r) > 0 else 0.0
        except Exception as exc:
            print(f"  conf={conf:.3f}  ERROR: {exc}")
            continue

        row = {"conf": conf, "mAP50": round(map50, 4),
               "precision": round(p, 4), "recall": round(r, 4), "f1": round(f1, 4)}
        rows.append(row)
        print(f"  {conf:6.3f}  {map50:7.4f}  {p:7.4f}  {r:7.4f}  {f1:7.4f}")

    return rows


def _update_settings_py(old_conf: float, new_conf: float) -> bool:
    """
    Add/update HELMET_CONF in ai_engine/config/settings.py.
    Returns True if file was modified.
    """
    if not SETTINGS_PY.exists():
        print(f"  [ERROR] settings.py not found: {SETTINGS_PY}")
        return False

    text = SETTINGS_PY.read_text(encoding="utf-8")

    # If HELMET_CONF already exists, update it
    if "HELMET_CONF" in text:
        import re
        new_text = re.sub(
            r'HELMET_CONF\s*=\s*parse_float\([^,]+,\s*[\d.]+\)',
            f'HELMET_CONF = parse_float(os.getenv("HELMET_CONF"), {new_conf})',
            text,
        )
        SETTINGS_PY.write_text(new_text, encoding="utf-8")
        print(f"  Updated HELMET_CONF: {old_conf} → {new_conf} in {SETTINGS_PY}")
    else:
        # Append after IOU_THRESHOLD line
        insert_after = f'IOU_THRESHOLD = parse_float(os.getenv("IOU_THRESHOLD"), 0.45)'
        if insert_after not in text:
            # Fallback: append at end
            new_line = (f'\n# Helmet confidence threshold (calibrated by finetune_ppe.py)\n'
                        f'HELMET_CONF = parse_float(os.getenv("HELMET_CONF"), {new_conf})\n')
            SETTINGS_PY.write_text(text + new_line, encoding="utf-8")
        else:
            new_line = (f'\n# Helmet confidence threshold (calibrated by finetune_ppe.py)\n'
                        f'HELMET_CONF = parse_float(os.getenv("HELMET_CONF"), {new_conf})')
            new_text = text.replace(insert_after, insert_after + new_line)
            SETTINGS_PY.write_text(new_text, encoding="utf-8")
        print(f"  Added HELMET_CONF = {new_conf} to {SETTINGS_PY}")

    return True


def run_calibration(args: argparse.Namespace) -> None:
    _banner("FT-03 -- Confidence Threshold Calibration")

    model_path = Path(args.model)
    if not model_path.exists():
        print(f"[ERROR] Model not found: {model_path}")
        print(f"  Run FT-02 first: python tools/finetune_ppe.py --data ... --epochs 30")
        sys.exit(1)

    if not DEFAULT_EVAL_DATA.exists():
        print(f"[ERROR] Eval dataset not found: {DEFAULT_EVAL_DATA}")
        print("  Download SHEL5K eval data first.")
        print("  (threshold_analysis.py --module helmet also requires this dataset)")
        sys.exit(1)

    try:
        from ultralytics import YOLO  # type: ignore  # noqa: F401
    except ImportError:
        print("[ERROR] ultralytics not installed: pip install ultralytics>=8.3.0")
        sys.exit(1)

    print(f"  Model  : {model_path}")
    print(f"  Dataset: {DEFAULT_EVAL_DATA}")
    print(f"  Steps  : 12 (conf 0.05 → 0.90)")
    print(f"\n  Note: threshold_analysis.py does not support --model flag;")
    print(f"  sweep logic adapted inline (same algorithm).\n")

    rows = _sweep_conf(model_path, DEFAULT_EVAL_DATA, steps=12)

    if not rows:
        print("[ERROR] Sweep returned no results. Check model and dataset paths.")
        sys.exit(1)

    best = max(rows, key=lambda x: x["f1"])
    old_conf = BASELINE["conf_prod"]
    new_conf = best["conf"]

    print(f"\n  Threshold calibration result:")
    print(f"    Old conf (production) : {old_conf:.3f}")
    print(f"    New best-F1 conf      : {new_conf:.3f}")
    delta_f1 = best["f1"] - BASELINE["f1"]
    print(f"    F1 improvement        : {delta_f1:+.4f} pp")
    print(f"\n  Recommendation: Update ai_engine/config/settings.py")
    print(f"    HELMET_CONF: {old_conf} → {new_conf}")

    if abs(new_conf - old_conf) <= 0.03:
        print(f"\n  Conf threshold {old_conf} remains optimal (delta <= 0.03). No change needed.")
        return

    # Show diff
    print(f"\n  Proposed diff to {SETTINGS_PY.relative_to(ROOT)}:")
    print(f"    + HELMET_CONF = parse_float(os.getenv(\"HELMET_CONF\"), {new_conf})")
    print(f"    - (was: {old_conf} hard-coded in HelmetChecker)")

    try:
        ans = input("\n  Update settings.py automatically? [y/N]: ").strip().lower()
    except EOFError:
        ans = "n"

    if ans == "y":
        if _update_settings_py(old_conf, new_conf):
            print(f"\n  settings.py updated. Rebuild + restart AI Engine to apply:")
            print(f"    docker compose build ai_engine && docker compose up -d ai_engine")
        else:
            print("  [ERROR] Could not update settings.py. Edit manually.")
    else:
        print(f"\n  No changes made. To apply manually, add to ai_engine/config/settings.py:")
        print(f'    HELMET_CONF = parse_float(os.getenv("HELMET_CONF"), {new_conf})')
        print(f"  Then update HelmetChecker to read settings.HELMET_CONF.")


# ──────────────────────────────────────────────────────────────────────────────
# Main
# ──────────────────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(
        description="PPE Fine-tune Pipeline -- FT-01/02 training, FT-03 calibration",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )

    # Training args
    parser.add_argument("--data",     default="data/training/merged_ppe.yaml",
                        help="Path to dataset yaml (default: data/training/merged_ppe.yaml)")
    parser.add_argument("--epochs",   type=int, default=30,
                        help="Training epochs (default: 30)")
    parser.add_argument("--batch",    type=int, default=16,
                        help="Batch size (default: 16, use 8 for CPU)")
    parser.add_argument("--device",   default="0",
                        help="Device: '0' for GPU 0, 'cpu' for CPU (default: 0)")
    parser.add_argument("--run-name", default="merged_v1",
                        help="Run name under runs/ppe_finetune/ (default: merged_v1)")
    parser.add_argument("--base",     default=None,
                        help="Base model path (default: ai_engine/models/yolo26s_PPE_01.pt)")
    parser.add_argument("--dry-run",  action="store_true",
                        help="Validate config and print args without running training")

    # Calibration args
    parser.add_argument("--calibrate", action="store_true",
                        help="FT-03: Run confidence threshold calibration")
    parser.add_argument("--model",    default=str(DEFAULT_OUTPUT_PT),
                        help="Model to calibrate (default: ai_engine/models/yolo26s_PPE_02.pt)")

    args = parser.parse_args()

    if args.calibrate:
        run_calibration(args)
    else:
        run_training(args)


if __name__ == "__main__":
    main()
