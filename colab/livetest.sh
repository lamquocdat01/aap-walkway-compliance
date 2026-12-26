#!/usr/bin/env bash
# One real rescue_epoch against a running session, into a scratch folder (does not touch results/<tag>/).
#   docker exec -d aap-colab bash livetest.sh <account N> <session>   -> results/.livetest_<session>.log
cd /workspace || exit 1
N="$1"; SESSION="$2"; RES="results/.livetest_$SESSION"
cfg=/workspace/colab-cli-config; [ "$N" = 1 ] || cfg="/workspace/colab-cli-config-$N"
export HOME="/tmp/acct$N"; mkdir -p "$HOME/.config"; ln -sfn "$cfg" "$HOME/.config/colab-cli"
rm -rf "$RES"; mkdir -p "$RES/resume"
log() { echo "[live $(date -u +%H:%M:%S)] $*"; }
. ./rescue_lib.sh
SETTLE_S=0
T0=$(date +%s)
if rescue_epoch; then log "RESULT: synced epoch $SYNCED_EPOCH"; else log "RESULT: nothing synced (SYNCED_EPOCH=$SYNCED_EPOCH)"; fi
log "took $(( $(date +%s) - T0 )) s"; ls -la "$RES" "$RES/resume"
for f in "$RES"/resume/*__*; do valid_file "$f" "$f" && echo "valid: $(basename "$f")" || echo "INVALID: $f"; done
log "LIVETEST END"
