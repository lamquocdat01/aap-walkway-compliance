"""Pull the training settings each run ACTUALLY used out of its Colab log (not the generator defaults).

Ultralytics prints the full 'engine/trainer:' argument line and the auto-optimizer choice; the DATA cell prints
'train N (+K RFS copies)'; RF-DETR prints its config. Only the first (non-resume) session of each run is taken.
  python colab/extract_settings.py
"""
import re
from pathlib import Path

R = Path(__file__).resolve().parent / "results"
ANSI = re.compile(r"\x1b\[[0-9;]*m")
KEYS = ["epochs", "batch", "imgsz", "optimizer", "lr0", "lrf", "momentum", "weight_decay", "warmup_epochs",
        "patience", "freeze", "cos_lr", "mosaic", "close_mosaic", "mixup", "copy_paste", "fliplr", "scale",
        "translate", "degrees", "hsv_h", "hsv_s", "hsv_v", "erasing", "auto_augment", "box", "cls", "dfl", "cls_pw",
        "amp", "seed", "deterministic", "pretrained", "model", "fraction", "max_det"]

for tag in ["h1_yolo26s_f0", "h1_yolo26s_f5", "h1_yolo26s_f11", "h1_yolo26s_f23", "h2_rtdetr-l", "h2_rfdetr-s"]:
    txt = ANSI.sub("", (R / f"{tag}.log").read_text(encoding="utf-8", errors="replace"))
    print("=" * 20, tag)
    for m in re.finditer(r"v1\.1: train (\d+) \(\+(\d+) RFS copies\)", txt):
        print("  DATA:", m.group(0))
        break
    for m in re.finditer(r"\[\[?'?v1\.1'?\]?.*?\{'train': \((\d+), (\d+)\).*", txt):
        print("  COUNTS:", m.group(0)[:200])
        break
    tr = [ln for ln in txt.splitlines() if "engine/trainer:" in ln and "resume=False" in ln]
    if tr:
        args = dict(re.findall(r"(\w+)=([^,]+)", tr[0].split("engine/trainer:", 1)[1]))
        print("  TRAINER:", ", ".join(f"{k}={args.get(k)}" for k in KEYS if k in args))
    for ln in txt.splitlines():
        if "optimizer:" in ln and ("SGD" in ln or "AdamW" in ln or "MuSGD" in ln):
            print("  OPT:", ln.strip()[:240])
            break
    for ln in txt.splitlines():
        if re.search(r"(?i)freezing layer|trainable", ln):
            print("  FRZ:", ln.strip()[:200])
            break
    if "rfdetr" in tag:
        pat = (r"(?i)\b(lr_encoder|lr_backbone|weight_decay|use_ema|ema_decay|num_queries|multi_scale|"
               r"expanded_scales|square_resize|dropout|grad_accum_steps|batch_size|resolution|lr_drop|warmup_epochs|"
               r"epochs|focal_alpha|cls_loss_coef|ia_bce_loss|varifocal_loss|group_detr|lr|num_classes|"
               r"early_stopping_patience|lr_scheduler|lr_min_factor)\b'?\"?\s*[:=]\s*([^,)\n]{1,40})")
        seen = {}
        for m in re.finditer(pat, txt):
            seen.setdefault(m.group(1).lower(), m.group(2).strip())
        print("  RF:", ", ".join(f"{k}={v}" for k, v in seen.items()))
