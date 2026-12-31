#!/usr/bin/env bash
# Is the per-epoch rescue of the running jobs working?  bash sync_check.sh <tag>...
for t in "$@"; do
  echo "== $t"
  grep -a -o -E '\[(run|watch) [0-9:]+\] (synced epoch [0-9]+ of [^ ]+ \([^)]*\)|rescue [^\r]*)' "results/$t.log" | tail -4
  ls results/"$t"/resume 2>/dev/null | sed 's/^/   /'
  cat results/"$t"/resume/*.epoch 2>/dev/null | sed 's/^/   epoch file: /'
done
