# Checkpoint rescue shared by run_colab.sh (own session) and job.sh (watching a session started elsewhere).
# Source it after setting: SESSION (Colab session name), RES (results/<tag>), and defining log().
#
# The notebook writes /content/out/CURRENT_RUN.txt while a run trains:
#   line 1  run key            line 2  run dir on the VM      line 3  history csv (relative to the run dir)
#   line 4+ files to rescue, relative to the run dir; the FIRST one is the resume checkpoint (mandatory)
# Older notebooks wrote only "key\nlast.pt path"; read_current derives the same lists for them.
#
# After every finished epoch the whole set is downloaded into a staging folder, validated (torch checkpoints are zip
# archives -> CRC test) and only then moved into results/<tag>/resume/ in one step, so the local copy is always ONE
# consistent epoch (last + best + history). Local names: <key>__<relative path, '/' written as '~'>.

valid_file() {  # $1 file to test, $2 target name (decides the check)
  case "$2" in
    *.pt|*.pth|*.ckpt) python3 -c 'import sys, zipfile; z = zipfile.ZipFile(sys.argv[1]); sys.exit(z.testzip() is not None)' "$1" 2>/dev/null ;;
    *.json) python3 -c 'import json, sys; json.load(open(sys.argv[1]))' "$1" 2>/dev/null ;;
    *) [ -s "$1" ] ;;
  esac
}

# download remote -> local atomically and validated (a failed or torn download never replaces a good local copy).
# The temp name is unique per process: an older runner may fetch the same file at the same time.
fetch() {
  local tmp="$2.part.$$.$RANDOM"
  if timeout "${FETCH_T:-1200}" colab download -s "$SESSION" "$1" "$tmp" >/dev/null 2>&1 && valid_file "$tmp" "$2"; then
    mv -f "$tmp" "$2"; return 0
  fi
  rm -f "$tmp"; return 1
}

remote_ls() { timeout 90 colab ls -s "$SESSION" "$1" 2>/dev/null | grep -v -i -E 'keyring|backend|pypi.org'; }

session_listed() {  # is the session $1 (default $SESSION) an active assignment of this account?
  timeout 60 colab sessions 2>/dev/null | grep -F '| Hardware:' | grep -q "^\[${1:-$SESSION}\]"
}

vm_alive() {  # 3 tries 20 s apart: one network hiccup must not be read as "VM lost" (that rests the account 4 h)
  local i
  for i in 1 2 3; do
    timeout 60 colab ls -s "$SESSION" /content/out >/dev/null 2>&1 && return 0
    [ "$i" -lt 3 ] && sleep 20
  done
  return 1
}

# all result files the notebook wrote to /content/out (fallback when MANIFEST.txt is missing)
fetch_out_all() {
  local f
  for f in $(remote_ls /content/out); do
    case "$f" in CURRENT_RUN.txt|MANIFEST.txt) continue ;; esac
    [ -f "$RES/$f" ] && [ "$f" != state.json ] && continue
    fetch "/content/out/$f" "$RES/$f" && log "fetched $f"
  done
}

read_current() {  # sets KEY RDIR PROG RELS from $RES/CURRENT_RUN.txt
  local f="$RES/CURRENT_RUN.txt"
  KEY="$(sed -n 1p "$f")"; RDIR="$(sed -n 2p "$f")"; PROG="$(sed -n 3p "$f")"
  [ -n "$KEY" ] && [ -n "$RDIR" ] || return 1
  if [ -n "$PROG" ]; then
    mapfile -t RELS < <(sed -n '4,$p' "$f" | grep -v '^$')
  elif [[ "$RDIR" == */weights/last.pt ]]; then           # old notebook, Ultralytics
    RDIR="${RDIR%/weights/last.pt}"; PROG="results.csv"; RELS=(weights/last.pt weights/best.pt results.csv)
  elif [[ "$RDIR" == */last.ckpt ]]; then                  # old notebook, RF-DETR
    RDIR="${RDIR%/last.ckpt}"; PROG="metrics.csv"
    RELS=(last.ckpt checkpoint_best_ema.pth checkpoint_best_regular.pth last_ema.pth metrics.csv)
  else
    return 1
  fi
  [ "${#RELS[@]}" -gt 0 ]
}

# Poll once. Returns 0 when a NEW finished epoch was synced, 1 otherwise. Always refreshes PROGRESS_SIG
# (changes whenever training writes history) and SYNCED_EPOCH.
PROGRESS_SIG=""; SYNCED_EPOCH=0
rescue_epoch() {
  fetch /content/out/state.json "$RES/state.json" || true
  fetch /content/out/CURRENT_RUN.txt "$RES/CURRENT_RUN.txt" || return 1
  read_current || return 1
  local pf="$RES/resume/.progress_${KEY}.csv"
  fetch "$RDIR/$PROG" "$pf" || return 1
  PROGRESS_SIG="$KEY:$(md5sum < "$pf" | cut -c1-32)"
  local n s
  n="$(python3 progress_epochs.py "$pf")" || return 1
  s="$(cat "$RES/resume/${KEY}.epoch" 2>/dev/null || echo 0)"
  SYNCED_EPOCH="$s"
  [ "$n" -gt "$s" ] || return 1
  sleep "${SETTLE_S:-45}"                                  # the checkpoint is written right after the history row
  local st="$RES/resume/.staging_${KEY}" rel dir name listing
  rm -rf "$st"; mkdir -p "$st"
  declare -A listed=()
  for rel in "${RELS[@]}"; do
    dir="$(dirname "$rel")"; name="$(basename "$rel")"
    [ -n "${listed[$dir]+x}" ] || listed[$dir]="$(remote_ls "$RDIR/${dir#.}")"
    listing="${listed[$dir]}"
    if grep -qxF "$name" <<<"$listing"; then
      fetch "$RDIR/$rel" "$st/${KEY}__${rel//\//\~}" \
        || { log "rescue $KEY epoch $n: $rel failed, retry next poll"; rm -rf "$st"; return 1; }
    elif [ "$rel" = "${RELS[0]}" ]; then
      log "rescue $KEY epoch $n: resume checkpoint $rel not on the VM yet"; rm -rf "$st"; return 1
    fi
  done
  mv -f "$st"/* "$RES/resume/" && rmdir "$st"
  echo "$n" > "$RES/resume/${KEY}.epoch"; SYNCED_EPOCH="$n"
  rm -f "$RES/resume/${KEY}_last.pt"                       # superseded copy of the old 20-min rescue
  log "synced epoch $n of $KEY ($(du -ch "$RES/resume/${KEY}__"* 2>/dev/null | tail -1 | cut -f1))"
  return 0
}

# delete the rescue files of runs that are finished (key present in state.json)
prune_finished() {
  [ -f "$RES/state.json" ] || return 0
  local f k
  for f in "$RES"/resume/*.epoch; do
    [ -f "$f" ] || continue
    k="$(basename "$f" .epoch)"
    if grep -q "\"$k\"" "$RES/state.json"; then
      rm -f "$RES/resume/${k}__"* "$RES/resume/${k}_last.pt" "$f" "$RES/resume/.progress_${k}.csv"
      log "removed rescue files of finished run $k"
    fi
  done
}
