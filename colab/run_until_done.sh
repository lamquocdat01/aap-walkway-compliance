#!/usr/bin/env bash
# Re-run run_colab.sh until every run of the notebook is in results/<tag>/state.json (each attempt resumes from the
# rescued state.json / checkpoint). For the long runs (RT-DETR-L, RF-DETR-S ~8 h) that outlive one free Colab VM.
#   docker exec -d aap-colab-2 bash run_until_done.sh notebooks/h2_rtdetr-l.ipynb
# Env: MAX_ATTEMPTS (default 8), WAIT_S between attempts (default 120; 900 after an allocation/quota failure).
set -uo pipefail
NB="${1:?usage: bash run_until_done.sh notebooks/<tag>.ipynb}"
TAG="$(basename "$NB" .ipynb)"
MAX_ATTEMPTS="${MAX_ATTEMPTS:-8}"
WAIT_S="${WAIT_S:-120}"
LOG="results/$TAG.log"
mkdir -p results
# expected runs = len(VARIANTS) x len(SEEDS), read from the CONFIG cell of the notebook
EXPECTED="$(python3 - "$NB" <<'EOF'
import ast, json, sys
src = "".join(json.load(open(sys.argv[1], encoding="utf-8"))["cells"][1]["source"])
v = {n.targets[0].id: ast.literal_eval(n.value) for n in ast.parse(src).body
     if isinstance(n, ast.Assign) and isinstance(n.targets[0], ast.Name) and n.targets[0].id in ("VARIANTS", "SEEDS")}
print(len(v["VARIANTS"]) * len(v["SEEDS"]))
EOF
)"
done_runs() {
  python3 - "results/$TAG/state.json" "$TAG" <<'EOF' 2>/dev/null || echo 0
import json, sys
s = json.load(open(sys.argv[1]))
print(sum(k.startswith(sys.argv[2] + "_") for k in s))
EOF
}
[ -n "${CHECK_ONLY:-}" ] && { echo "$TAG expected=$EXPECTED done=$(done_runs)"; exit 0; }
for attempt in $(seq 1 "$MAX_ATTEMPTS"); do
  echo "[until $(date -u +%H:%M:%S)] attempt $attempt/$MAX_ATTEMPTS  ($(done_runs)/$EXPECTED runs done)" | tee -a "$LOG"
  bash run_colab.sh "$NB" >> "$LOG" 2>&1
  rc=$?
  if [ "$(done_runs)" -ge "$EXPECTED" ]; then
    echo "[until $(date -u +%H:%M:%S)] ALL DONE ($EXPECTED runs) after $attempt attempt(s)" | tee -a "$LOG"; exit 0
  fi
  w="$WAIT_S"; [ "$rc" -eq 3 ] && w=900       # allocation failed (quota): wait longer
  echo "[until $(date -u +%H:%M:%S)] attempt $attempt ended rc=$rc, not finished; retry in ${w}s" | tee -a "$LOG"
  sleep "$w"
done
echo "[until $(date -u +%H:%M:%S)] GAVE UP after $MAX_ATTEMPTS attempts" | tee -a "$LOG"; exit 1
