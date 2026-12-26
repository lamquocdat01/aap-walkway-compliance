#!/usr/bin/env bash
# Runner/watcher events and errors of one or more jobs:  docker exec aap-colab bash events.sh <tag> [tag...] [-n N]
N=12; tags=()
while [ $# -gt 0 ]; do case "$1" in -n) N="$2"; shift 2 ;; *) tags+=("$1"); shift ;; esac; done
for t in "${tags[@]}"; do
  echo "== $t"
  tr '\r' '\n' < "results/$t.log" | grep -a -E '^\[(run|until|watch) |Error|Traceback|rc=' | tail -n "$N"
done
