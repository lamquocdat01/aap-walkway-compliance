#!/usr/bin/env bash
# Sidecar rescue for a session started by ANOTHER runner (e.g. an older run_colab.sh in another container):
# copy the checkpoint set after every finished epoch until the session disappears. Read-only on the VM.
#   bash watch_session.sh <tag>        (HOME must point at the account that owns the session; fleet.sh does this)
set -uo pipefail
TAG="${1:?usage: bash watch_session.sh <tag>}"
SESSION="$TAG"; RES="results/$TAG"; POLL_S="${POLL_S:-60}"
mkdir -p "$RES/resume"
log() { echo "[watch $(date -u +%H:%M:%S)] $*"; }
# shellcheck source=rescue_lib.sh
. ./rescue_lib.sh
STALL_MIN="${STALL_MIN:-45}"
log "watching session $SESSION (account home $HOME)"
miss=0; dead=0; last_sig=""; last_change=$(date +%s)
while :; do
  if session_listed; then
    miss=0
    if vm_alive; then dead=0; rescue_epoch; else dead=$((dead + 1)); fi
    [ -n "$PROGRESS_SIG" ] && [ "$PROGRESS_SIG" != "$last_sig" ] && { last_sig="$PROGRESS_SIG"; last_change=$(date +%s); }
    # take over a hung session: VM unreachable, or training history unchanged for STALL_MIN (the notebook writes it
    # at least every epoch; setup/eval phases are shorter than STALL_MIN). Stopping makes the old runner's exec fail,
    # and fleet.sh restarts the job from the rescued checkpoint set.
    if [ "$dead" -ge 3 ] || [ $(( $(date +%s) - last_change )) -ge $((STALL_MIN * 60)) ]; then
      log "session $SESSION hung (vm checks failed: $dead, minutes without progress: $(( ($(date +%s) - last_change) / 60 ))) - colab stop"
      timeout 120 colab stop -s "$SESSION" >/dev/null 2>&1
    fi
  else
    miss=$((miss + 1))
  fi
  [ "$miss" -ge 3 ] && { log "session $SESSION is gone"; break; }
  sleep "$POLL_S"
done
prune_finished
