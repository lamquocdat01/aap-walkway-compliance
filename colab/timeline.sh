#!/usr/bin/env bash
# Per job: attempts (new / exec / exit code) and synced epochs, in time order.  bash timeline.sh <tag>...
for t in "$@"; do
  echo "== $t"
  grep -a -o -E '\[(run|watch) [0-9:]+\] (colab exec -f|exec exit code [0-9]+[^\r]*|allocation failed|synced epoch [0-9]+|VM [^\r]*|session [^\r]*gone)' \
    "results/$t.log" | grep -v 'allocation failed' | tail -n "${N:-14}"
  echo "   allocation failures: $(grep -a -c 'allocation failed' "results/$t.log")"
done
