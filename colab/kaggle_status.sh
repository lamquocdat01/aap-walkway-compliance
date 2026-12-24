#!/usr/bin/env bash
# Kaggle side: launch log (without progress bars), kernel states, quota.   docker exec aap-colab bash kaggle_status.sh
cd /workspace || exit 1
echo "== kaggle.log"
tr '\r' '\n' < results/kaggle.log | grep -v -E '%\||^\s*$' | tail -n "${1:-12}" | cut -c1-200
echo "== kernels"
for t in h2_rfdetr-s h2_rtdetr-l h1_yolo26s_f11; do
  k="trungdngl/aap-resume-${t//_/-}"
  printf '  %-36s %s\n' "$k" "$(bash kg.sh kernels status "$k" 2>&1 | tail -1 | cut -c1-120)"
done
echo "== quota"; bash kg.sh quota 2>&1 | sed -n 3p
