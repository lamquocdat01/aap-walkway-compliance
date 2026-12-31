#!/usr/bin/env bash
# Did the resumed attempts join their uploads and restore the checkpoint set?  bash resume_check.sh <tag>...
# current attempt only: everything after the last "colab exec" line (found by byte offset, fast on big logs)
for t in "$@"; do
  f="results/$t.log"; echo "== $t"
  off=$(grep -a -b -o '\] colab exec -f' "$f" | tail -1 | cut -d: -f1)
  tail -c +"$(( ${off:-0} + 1 ))" "$f" | tr '\r' '\n' \
    | grep -a -E 'colab exec|Executing cell|joined |RESTORED|MID-RUN|TRAINING ALREADY|Error|mismatch|STATE LOADED|Resuming|synced epoch|[0-9]+/30 ' \
    | tail -n "${N:-10}" | cut -c1-200
done
