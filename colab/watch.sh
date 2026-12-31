#!/usr/bin/env bash
# Progress of the runs started with run_colab.sh: last useful lines of every results/*.log and the sessions of each
# account container.  Usage (host):  docker exec aap-colab bash watch.sh [lines]
N="${1:-8}"
for f in results/*.log; do
  [ -f "$f" ] || continue
  echo "== $f  ($(date -u -r "$f" +%H:%M:%S) UTC)"
  # colab exec rewrites progress lines with \r; keep the last state of each line, drop keyring noise
  tr '\r' '\n' < "$f" | grep -v -i -E 'keyring|^\s*$' | tail -n "$N"
done
echo "== sessions (this container's account)"
colab sessions 2>&1 | grep -v -i keyring
