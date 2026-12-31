#!/usr/bin/env bash
# Download a kernel's output and print the tail of its run log (errors).  bash kaggle_log.sh <tag> [lines]
cd /workspace || exit 1
t="$1"; k="trungdngl/aap-resume-${t//_/-}"; d="/tmp/klog/$t"
rm -rf "$d"; mkdir -p "$d"
bash kg.sh kernels output "$k" -p "$d" >/dev/null 2>&1
ls "$d"
for f in "$d"/*.log; do
  [ -f "$f" ] || continue
  python3 - "$f" <<'EOF' | tail -n "${2:-40}" | cut -c1-220
import json, sys
try:
    for e in json.load(open(sys.argv[1])): print(e.get("data", ""), end="")
except Exception:
    print(open(sys.argv[1]).read())
EOF
done
