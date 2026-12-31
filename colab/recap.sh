#!/usr/bin/env bash
# What ran on Colab since the scheduler restart: starts/finishes per job + last epoch of each finished run.
cd /workspace || exit 1
echo "== fleet.log (no 'no GPU' lines)"
grep -v "no GPU" results/fleet.log | tail -15
echo "== supervisor"
tail -5 results/supervisor.log 2>/dev/null
for t in h1_yolo26s_f11 h2_rtdetr-l h2_rfdetr-s; do
  echo "== $t"
  cat "results/$t/${t}_summary.csv"; echo
  for f in results/$t/*_results.csv results/$t/*_metrics.csv; do
    [ -f "$f" ] && echo "rows: $(($(wc -l < "$f") - 1))  ($f)"
  done
done
echo "== compare"; ls results/compare
