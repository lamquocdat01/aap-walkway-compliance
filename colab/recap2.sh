#!/usr/bin/env bash
# Last epoch reached by each resumed run (checks that the run really finished / early-stopped).
cd /workspace/results || exit 1
echo "rtdetr-l epochs: $(tail -n +2 h2_rtdetr-l/h2_rtdetr-l_v1.1_s0_results.csv | cut -d, -f1 | tr -s ' ' | tr '\n' ' ')"
echo "f11 last epoch: $(tail -1 h1_yolo26s_f11/h1_yolo26s_f11_v1.1_s0_results.csv | cut -d, -f1)"
python3 - <<'EOF'
import csv
rows = list(csv.DictReader(open("h2_rfdetr-s/h2_rfdetr-s_v1.1_s0_metrics.csv")))
ep = [int(float(r["epoch"])) for r in rows if r.get("epoch")]
print("rfdetr-s max epoch:", max(ep))
vk = [k for k in rows[0] if "val" in k and ("map" in k.lower() or "ap50" in k.lower())]
print("rfdetr-s val mAP columns:", vk)
best = {}
for r in rows:
    for k in vk:
        if r.get(k):
            best.setdefault(k, {})[int(float(r["epoch"]))] = float(r[k])
for k, d in best.items():
    print(k, " ".join(f"{e}:{v:.3f}" for e, v in sorted(d.items())))
EOF
python3 - <<'EOF'
import csv
rows = list(csv.DictReader(open("h2_rtdetr-l/h2_rtdetr-l_v1.1_s0_results.csv")))
k = [c for c in rows[0] if "mAP50(B)" in c][0]
print("rtdetr-l val mAP50:", " ".join(f"{int(float(r['epoch']))}:{float(r[k]):.3f}" for r in rows))
EOF
grep -h -i -E "early|stopping|patience|stopped" h2_rfdetr-s/resume/*.log h2_rtdetr-l/resume/*.log ../results/*.log 2>/dev/null | tail -8
ls h2_rfdetr-s/resume h2_rtdetr-l/resume
