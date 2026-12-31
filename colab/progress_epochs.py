"""Number of FINISHED epochs in a training history csv (used by rescue_lib.sh to decide when to sync checkpoints).

Ultralytics results.csv : one row per finished epoch, 1-based `epoch`          -> max(epoch)
RF-DETR metrics.csv     : step rows + one row with val metrics per epoch, 0-based -> max(epoch with val/mAP_50) + 1
The maximum (not a row count) keeps working when a resumed run starts a new csv.
"""
import csv
import sys


def epochs_done(path):
    with open(path, newline="", encoding="utf-8") as f:
        rows = [{(k or "").strip(): (v or "").strip() for k, v in r.items()} for r in csv.DictReader(f)]
    if not rows:
        return 0
    if "val/mAP_50" in rows[0]:
        done = [int(float(r["epoch"])) for r in rows if r.get("val/mAP_50") and r.get("epoch")]
        return max(done) + 1 if done else 0
    return max((int(float(r["epoch"])) for r in rows if r.get("epoch")), default=0)


if __name__ == "__main__":
    try:
        print(epochs_done(sys.argv[1]))
    except Exception as e:  # unreadable/partial file: report "unknown" so the caller does not sync
        print(f"progress_epochs: {e}", file=sys.stderr)
        sys.exit(1)
