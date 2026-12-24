#!/usr/bin/env bash
# One Colab attempt for one generated notebook: allocate -> upload secrets/resume files -> run -> fetch -> ALWAYS stop.
# Runs INSIDE an account container (cwd /workspace = colab/ of the repository); normally started by fleet.sh:
#   docker exec aap-colab bash run_colab.sh notebooks/h1_yolo26s_f0.ipynb
# Re-running the same command resumes: finished runs are skipped (state.json); an unfinished run continues from the
# checkpoint set (last + best + history) rescued after its last finished epoch.
#
# Exit codes: 0 notebook finished | 3 no GPU (free quota used up / no capacity) | 4 upload failed | 5 VM lost while
# running (quota cut or 12 h limit) | other = notebook/CLI error (see the log and notebooks/<tag>_output.ipynb).
#
# Environment (all optional):
#   SESSION       Colab session name             (default: notebook name)
#   GPU           accelerator for `colab new`     (default: T4; empty = CPU, for a quick smoke test only)
#   EXEC_TIMEOUT  idle seconds before exec fails  (default: 3600; 0 = no limit; colab-cli >= 0.8 idle semantics)
#   POLL_S        seconds between rescue polls    (default: 60; a checkpoint set is copied after EVERY finished epoch)
#   STALL_MIN     minutes without training progress before an orphaned kernel is given up (default: 30)
#   KAGGLE_TOKEN  local token file                (default: .kaggle_secrets/kaggle_api_token.txt)
set -uo pipefail

NB="${1:?usage: bash run_colab.sh notebooks/<tag>.ipynb}"
[ -f "$NB" ] || { echo "[run] notebook not found: $NB (paths are relative to /workspace = colab/)"; exit 2; }
TAG="$(basename "$NB" .ipynb)"
SESSION="${SESSION:-$TAG}"
GPU="${GPU-T4}"
EXEC_TIMEOUT="${EXEC_TIMEOUT:-3600}"
POLL_S="${POLL_S:-60}"
STALL_MIN="${STALL_MIN:-30}"
KAGGLE_TOKEN="${KAGGLE_TOKEN:-.kaggle_secrets/kaggle_api_token.txt}"
RES="results/$TAG"
mkdir -p "$RES/resume"
log() { echo "[run $(date -u +%H:%M:%S)] $*"; }
# shellcheck source=rescue_lib.sh
. ./rescue_lib.sh

[ -f "$KAGGLE_TOKEN" ] || { log "missing Kaggle token $KAGGLE_TOKEN (see README, section Credentials)"; exit 2; }

POLL_PID=""
cleanup() {
  [ -n "$POLL_PID" ] && kill "$POLL_PID" 2>/dev/null
  log "colab stop -s $SESSION"
  colab stop -s "$SESSION" || log "WARNING: stop failed - check 'colab sessions' and stop it by hand"
}

session_listed && { log "session $SESSION already exists (another runner?) - not starting a second copy"; exit 6; }

log "colab new -s $SESSION ${GPU:+--gpu $GPU}"
if ! colab new -s "$SESSION" ${GPU:+--gpu "$GPU"}; then
  session_listed && colab stop -s "$SESSION" >/dev/null 2>&1
  log "allocation failed: no GPU for this account now (free quota used up or no capacity)"; exit 3
fi
trap cleanup EXIT
trap 'exit 130' INT TERM

upload_one() {  # 3 tries
  local i
  for i in 1 2 3; do colab upload -s "$SESSION" "$1" "$2" >/dev/null 2>&1 && return 0; sleep 10; done
  return 1
}
# `colab upload` (Jupyter contents API) rejects files of ~200 MB and more (measured: 100 MB ok, 200 MB HTTP 400).
# Bigger files go up as 90 MB parts <remote>.part000, ... plus <remote>.sha256; the notebook joins and verifies them
# (join_uploaded in the TRAIN cell). A resume file that does not arrive must stop the attempt (else training restarts
# from epoch 0 and burns the quota).
upload() {
  local src="$1" dst="$2" size tmp p
  size=$(stat -c %s "$src")
  [ "$size" -lt $((95 * 1048576)) ] && { upload_one "$src" "$dst"; return; }
  tmp="$(mktemp -d)"
  split -b 90M -d -a 3 "$src" "$tmp/part"
  sha256sum "$src" | cut -c1-64 > "$tmp/sha"
  for p in "$tmp"/part*; do
    upload_one "$p" "$dst.$(basename "$p")" || { rm -rf "$tmp"; return 1; }
  done
  upload_one "$tmp/sha" "$dst.sha256" || { rm -rf "$tmp"; return 1; }
  log "  $(basename "$src"): $(ls "$tmp"/part* | wc -l) parts of 90 MB"
  rm -rf "$tmp"
}
# flat remote paths: `colab upload` does not create folders
upload "$KAGGLE_TOKEN" /content/kaggle_api_token.txt || { log "upload of the Kaggle token failed"; exit 4; }
if [ -f "$RES/state.json" ]; then
  upload "$RES/state.json" /content/resume_state.json && log "uploaded state.json (resume)" \
    || { log "upload of state.json failed"; exit 4; }
fi
for f in "$RES"/resume/*__*; do
  [ -f "$f" ] || continue
  case "$f" in *.part*) continue ;; esac
  upload "$f" "/content/resume__$(basename "$f")" && log "uploaded $(basename "$f") (resume)" \
    || { log "upload of $(basename "$f") failed"; exit 4; }
  k="$(basename "$f" | sed 's/__.*//')"; rm -f "$RES/resume/${k}_last.pt"   # set supersedes the old 20-min copy
done
for f in "$RES"/resume/*_last.pt; do                       # rescue files of the previous runner version
  [ -f "$f" ] || continue
  b="$(basename "$f" _last.pt)"
  upload "$f" "/content/resume_${b}_last.pt" && log "uploaded last.pt of $b (resume, old format)" \
    || { log "upload of $f failed"; exit 4; }
done

T0=$(date +%s)
log "colab exec -f $NB --timeout $EXEC_TIMEOUT  (output: ${NB%.ipynb}_output.ipynb)"
colab exec -s "$SESSION" -f "$NB" --timeout "$EXEC_TIMEOUT" < /dev/null &
EXEC_PID=$!

# copy the checkpoint set after every finished epoch: a lost VM costs at most one epoch of training.
# A VM taken away (quota) can leave `colab exec` hanging on "Connection was lost": after 3 failed liveness checks
# in a row the exec client is killed, so the job moves to another account at once instead of after EXEC_TIMEOUT.
(
  miss=0
  while sleep "$POLL_S"; do
    if vm_alive; then miss=0; rescue_epoch; else miss=$((miss + 1)); fi
    if [ "$miss" -ge 3 ]; then log "VM unreachable for 3 checks - stopping the exec client"; kill "$EXEC_PID"; break; fi
  done
) &
POLL_PID=$!

wait "$EXEC_PID"
RC=$?
log "exec exit code $RC after $(( ($(date +%s) - T0) / 60 )) min"

if [ "$RC" -ne 0 ]; then
  if ! vm_alive; then
    kill "$POLL_PID" 2>/dev/null; POLL_PID=""
    log "VM is gone (free quota cut or 12 h session limit)"; RC=5
  else
    # the client lost its connection but the VM lives: the kernel may still be training. Keep rescuing while the
    # training history keeps changing; stop after STALL_MIN minutes without change or when the VM goes away.
    log "VM still alive after exec error: watching the kernel (gives up after ${STALL_MIN} min without progress)"
    kill "$POLL_PID" 2>/dev/null; POLL_PID=""
    last_sig=""; last_change=$(date +%s)
    while vm_alive; do
      rescue_epoch
      [ "$PROGRESS_SIG" != "$last_sig" ] && { last_sig="$PROGRESS_SIG"; last_change=$(date +%s); }
      fetch /content/out/CURRENT_RUN.txt "$RES/.cur_probe" || { log "kernel finished the training cell"; break; }
      [ $(( $(date +%s) - last_change )) -ge $((STALL_MIN * 60)) ] && { log "no progress for ${STALL_MIN} min"; break; }
      sleep "$POLL_S"
    done
    rm -f "$RES/.cur_probe"
  fi
fi
[ -n "$POLL_PID" ] && kill "$POLL_PID" 2>/dev/null; POLL_PID=""

# results listed by the notebook; without MANIFEST (failed/orphaned run) take every file in /content/out
if [ "$RC" -ne 5 ]; then
  if fetch /content/out/MANIFEST.txt "$RES/MANIFEST.txt"; then
    while IFS= read -r f; do
      [ -n "$f" ] && { fetch "/content/out/$f" "$RES/$f" && log "fetched $f" || log "WARNING: could not fetch $f"; }
    done < "$RES/MANIFEST.txt"
  else
    rescue_epoch; fetch_out_all
  fi
fi
prune_finished
exit "$RC"
