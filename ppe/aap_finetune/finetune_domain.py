#!/usr/bin/env python3
"""
Domain Fine-tune -- FT-04b
Thin wrapper around finetune_ppe.py with factory-floor specific defaults.

Trains on annotated domain frames (from extract_domain_frames.py + Roboflow).
Loads from yolo26s_PPE_02.pt (FT-02 output) for minimal overwriting of merged training.

Usage:
    python tools/finetune_domain.py --data data/training/domain_yolo/dataset.yaml
    python tools/finetune_domain.py --data data/training/domain_yolo/dataset.yaml --epochs 30
    python tools/finetune_domain.py --help
"""

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).parent.parent

# Domain-specific defaults
DOMAIN_DEFAULTS = {
    "epochs":    20,
    "freeze":    15,       # freeze more layers -- only fine-tune final layers
    "lr0":       0.0005,   # smaller LR -- avoid overwriting merged training
    "lrf":       0.01,
    "batch":     8,        # smaller batch for small dataset
    "run_name":  "domain_v1",
    "project":   "runs/ppe_domain",
    "output":    ROOT / "ai_engine/models/yolo26s_PPE_domain.pt",
}

MODEL_FT02 = ROOT / "ai_engine/models/yolo26s_PPE_02.pt"
MODEL_FT01 = ROOT / "ai_engine/models/yolo26s_PPE_01.pt"


def _banner(msg: str) -> None:
    print(f"\n{'='*60}")
    print(f"  {msg}")
    print(f"{'='*60}")


def _resolve_base_model() -> "Path | None":
    if MODEL_FT02.exists():
        return MODEL_FT02
    print(f"[WARNING] {MODEL_FT02.name} not found.")
    print("  Run FT-02 first:")
    print("    python tools/finetune_ppe.py --data data/training/merged_ppe.yaml "
          "--epochs 30 --device 0")
    if MODEL_FT01.exists():
        print(f"  Falling back to {MODEL_FT01.name} ...")
        return MODEL_FT01
    print(f"[ERROR] Neither {MODEL_FT02.name} nor {MODEL_FT01.name} found.")
    print(f"  Expected at: {MODEL_FT01}")
    return None


def main() -> None:
    parser = argparse.ArgumentParser(
        description="PPE Domain Fine-tune -- FT-04b (factory-floor specific)",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument("--data",     required=True,
                        help="Path to domain dataset yaml "
                             "(e.g. data/training/domain_yolo/dataset.yaml)")
    parser.add_argument("--epochs",   type=int, default=DOMAIN_DEFAULTS["epochs"],
                        help=f"Training epochs (default: {DOMAIN_DEFAULTS['epochs']})")
    parser.add_argument("--batch",    type=int, default=DOMAIN_DEFAULTS["batch"],
                        help=f"Batch size (default: {DOMAIN_DEFAULTS['batch']})")
    parser.add_argument("--device",   default="0",
                        help="Device: '0' for GPU, 'cpu' for CPU (default: 0)")
    parser.add_argument("--run-name", default=DOMAIN_DEFAULTS["run_name"],
                        help=f"Run name (default: {DOMAIN_DEFAULTS['run_name']})")
    parser.add_argument("--dry-run",  action="store_true",
                        help="Validate config and print args without running training")
    args = parser.parse_args()

    _banner("FT-04b -- Domain Fine-tune (factory-floor PPE)")

    data_yaml = Path(args.data)
    if not data_yaml.exists():
        print(f"[ERROR] Dataset yaml not found: {data_yaml}")
        print("  Steps to create domain dataset:")
        print("    1. python tools/extract_domain_frames.py --video <video.mp4> "
              "--output data/training/domain_frames/")
        print("    2. Upload images/ to Roboflow, annotate with nc=8 classes")
        print("    3. Export YOLOv8 format to data/training/domain_yolo/")
        sys.exit(1)

    base_model = _resolve_base_model()
    if base_model is None:
        sys.exit(1)

    print(f"  Base model  : {base_model.name}")
    print(f"  Data        : {data_yaml}")
    print(f"  Epochs      : {args.epochs} (default {DOMAIN_DEFAULTS['epochs']})")
    print(f"  Batch       : {args.batch}")
    print(f"  Device      : {args.device}")
    print(f"  Freeze      : {DOMAIN_DEFAULTS['freeze']} layers (more than FT-02)")
    print(f"  LR          : {DOMAIN_DEFAULTS['lr0']} (conservative -- small dataset)")
    print(f"  Output      : {DOMAIN_DEFAULTS['output']}")

    if args.dry_run:
        print("\n  [DRY RUN] Config validated. No training performed.")
        print("  Tip: domain dataset is typically 50-200 images; expect 5-30 min on GPU.")
        return

    try:
        from ultralytics import YOLO  # type: ignore
    except ImportError:
        print("[ERROR] ultralytics not installed: pip install ultralytics>=8.3.0")
        sys.exit(1)

    train_args = dict(
        data         = str(data_yaml),
        epochs       = args.epochs,
        imgsz        = 640,
        batch        = args.batch,
        lr0          = DOMAIN_DEFAULTS["lr0"],
        lrf          = DOMAIN_DEFAULTS["lrf"],
        freeze       = DOMAIN_DEFAULTS["freeze"],
        optimizer    = "AdamW",
        momentum     = 0.937,
        weight_decay = 0.0005,
        perspective  = 0.4,
        degrees      = 10,
        flipud       = 0.1,
        fliplr       = 0.5,
        hsv_h        = 0.015,
        hsv_s        = 0.7,
        hsv_v        = 0.7,
        blur         = 2.5,
        mosaic       = 0.5,         # lighter mosaic for small dataset
        copy_paste   = 0.2,
        plots        = True,
        project      = DOMAIN_DEFAULTS["project"],
        name         = args.run_name,
        exist_ok     = True,
        device       = args.device,
    )

    print(f"\n  Starting domain fine-tune ...")
    model = YOLO(str(base_model))
    model.train(**train_args)

    # Copy best.pt to output
    run_dir = ROOT / DOMAIN_DEFAULTS["project"] / args.run_name
    best_pt = run_dir / "weights" / "best.pt"
    out_pt  = DOMAIN_DEFAULTS["output"]
    if best_pt.exists():
        import shutil
        shutil.copy2(best_pt, out_pt)
        print(f"\n  Saved: {out_pt}")
        print(f"\n  Next step -- calibrate threshold:")
        print(f"    python tools/finetune_ppe.py --calibrate --model {out_pt}")
        print(f"  Or evaluate:")
        print(f"    python tools/evaluate_model.py --module helmet --report")
    else:
        print(f"\n  [WARNING] best.pt not found at {best_pt}")
        print(f"  Copy manually: cp {best_pt} {out_pt}")


if __name__ == "__main__":
    main()
