#!/usr/bin/env bash
# Is the wall-time per epoch recoverable for resumed runs? (ultralytics 'time' column, RF-DETR step timestamps)
cd /workspace/results || exit 1
for t in h1_yolo26s_f11 h2_rtdetr-l h1_yolo26s_f0; do
  f=$(ls $t/*_results.csv | head -1)
  python3 - "$f" <<'EOF'
import csv, sys
rows = list(csv.DictReader(open(sys.argv[1])))
print(sys.argv[1], "time col:", " ".join(f"{int(float(r['epoch']))}:{float(r['time'])/60:.0f}" for r in rows))
EOF
done
head -1 h2_rfdetr-s/h2_rfdetr-s_v1.1_s0_metrics.csv | tr ',' '\n' | grep -i -E "time|sec|duration" || echo "rfdetr: no time column"
echo "== scheduler"; ps -eo pid,args | grep -E "fleet|supervisor" | grep -v grep || echo "scheduler stopped"
grep -h "train_min\|resume" ../compare_with_t4.py 2>/dev/null | head -5
