#!/usr/bin/env bash
# Quota-aware scheduler for the free Colab accounts: ONE process (in aap-colab) drives all accounts.
#   docker exec -d aap-colab bash fleet.sh            # log: results/fleet.log, status: bash fleet_status.sh
#
# Why: a free account gets a few GPU hours, then `colab new` fails or the running VM is taken away. A job must then
# continue on ANOTHER account from the checkpoint set rescued after its last finished epoch, instead of waiting on
# the exhausted one. Rules:
#   * jobs (fleet_jobs.txt, priority order) run one per account; an account runs one job at a time;
#   * a session started by someone else (old runner) is never touched: it is watched (watch_session.sh) for rescue;
#   * rc 3 (no GPU) or 5 (VM lost) -> the account rests COOLDOWN_H hours, the job goes back to the queue at once;
#   * any other failure 3x in a row for one job -> the job is parked as FAILED (a bug must not burn the quota);
#   * a job is done when every run of its notebook is in results/<tag>/state.json.
# Accounts: N -> /workspace/colab-cli-config (N=1) or /workspace/colab-cli-config-N, used through HOME=/tmp/acctN.
set -uo pipefail
cd /workspace || exit 1
ACCOUNTS="${ACCOUNTS:-1 2 3 4 5}"
JOBS_FILE="${JOBS_FILE:-fleet_jobs.txt}"
COOLDOWN_H="${COOLDOWN_H:-4}"   # after a VM was taken away mid-run
PROBE_H="${PROBE_H:-1}"         # after `colab new` found no GPU (a failed allocation uses no quota)
TICK_S="${TICK_S:-60}"
MAX_FAIL="${MAX_FAIL:-3}"
F=results/.fleet; mkdir -p "$F/locks"
LOG=results/fleet.log
log() { echo "[fleet $(date -u '+%m-%d %H:%M:%S')] $*" | tee -a "$LOG"; }

acct_home() {
  local n="$1" h="/tmp/acct$1" cfg="/workspace/colab-cli-config"
  [ "$n" = 1 ] || cfg="/workspace/colab-cli-config-$n"
  mkdir -p "$h/.config"; ln -sfn "$cfg" "$h/.config/colab-cli"; echo "$h"
}
# session lines look like "[<name>] gpu-t4-... | Hardware: ..."; CLI messages also start with "[colab] ..." and must
# not count as a session (that bug marked every account busy once no session was left, 19/12 14:35-17:12)
acct_sessions() {
  HOME="$(acct_home "$1")" timeout 60 colab sessions 2>/dev/null | grep -F '| Hardware:' \
    | sed -n 's/^\[\([^]]*\)\].*/\1/p'
}

expected_runs() {
  python3 - "notebooks/$1.ipynb" <<'EOF'
import ast, json, sys
src = "".join(json.load(open(sys.argv[1], encoding="utf-8"))["cells"][1]["source"])
v = {n.targets[0].id: ast.literal_eval(n.value) for n in ast.parse(src).body
     if isinstance(n, ast.Assign) and isinstance(n.targets[0], ast.Name) and n.targets[0].id in ("VARIANTS", "SEEDS")}
print(len(v["VARIANTS"]) * len(v["SEEDS"]))
EOF
}
done_runs() {
  python3 - "results/$1/state.json" "$1" <<'EOF' 2>/dev/null || echo 0
import json, sys
s = json.load(open(sys.argv[1])); print(sum(k.startswith(sys.argv[2] + "_") for k in s))
EOF
}
job_done() { [ "$(done_runs "$1")" -ge "$(expected_runs "$1")" ]; }
locked() { ! flock -n "$F/locks/$1" true; }       # a runner or watcher of this tag holds the lock

run_job() {  # background: one attempt of job $1 on account $2, under the tag lock
  local tag="$1" n="$2"
  (
    flock -n 9 || exit 0
    echo "$n" > "$F/acct.$tag"            # account in use while allocating (no session listed yet)
    HOME="$(acct_home "$n")" bash run_colab.sh "notebooks/$tag.ipynb" >> "results/$tag.log" 2>&1
    rc=$?
    rm -f "$F/acct.$tag"
    # written BEFORE the tag lock is released: the scheduler must see the result (and the account cooldown) before
    # it can start the job again, else a job that just found no GPU is retried on the same exhausted account
    echo "$rc $n $(date +%s)" > "$F/last.$tag.tmp" && mv -f "$F/last.$tag.tmp" "$F/last.$tag"
  ) 9>"$F/locks/$tag"
}
watch_job() {
  local tag="$1" n="$2"
  ( flock -n 9 || exit 0; HOME="$(acct_home "$n")" bash watch_session.sh "$tag" >> "results/$tag.log" 2>&1 ) \
    9>"$F/locks/$tag"
}

# single instance by pid file (an flock fd would be inherited by the jobs started below and outlive this process)
P="$F/fleet.pid"
if [ -f "$P" ] && kill -0 "$(cat "$P")" 2>/dev/null && grep -q 'fleet.sh' "/proc/$(cat "$P")/cmdline" 2>/dev/null
then echo "fleet.sh already running (pid $(cat "$P"))"; exit 0; fi
echo $$ > "$P"
trap 'log "fleet.sh exiting (signal/err, line $LINENO)"' EXIT
log "start: accounts [$ACCOUNTS], jobs [$(grep -v '^#' "$JOBS_FILE" | xargs)], cooldown ${COOLDOWN_H} h"
while :; do
  now=$(date +%s); echo "$now" > "$F/heartbeat"
  # 1. results of finished attempts -> cooldowns / failure counters
  for f in "$F"/last.*; do
    [ -f "$f" ] || continue
    tag="${f##*/last.}"; read -r rc n _ < "$f"; rm -f "$f"
    case "$rc" in
      0) rm -f "$F/fail.$tag"; log "$tag: attempt on account $n ended rc=0 ($(done_runs "$tag")/$(expected_runs "$tag") runs done)" ;;
      5) echo $((now + COOLDOWN_H * 3600)) > "$F/cool.$n"; rm -f "$F/fail.$tag"
         log "$tag: account $n lost its VM (quota cut) -> account rests ${COOLDOWN_H} h, job requeued" ;;
      3) # no GPU at allocation costs nothing: probe again sooner (free quota comes back at an unknown time)
         echo $((now + PROBE_H * 3600)) > "$F/cool.$n"; rm -f "$F/fail.$tag"
         log "$tag: account $n has no GPU (rc=3) -> re-probe in ${PROBE_H} h, job requeued" ;;
      6|99) log "$tag: attempt skipped (session/lock already taken, rc=$rc)" ;;
      *) c=$(( $(cat "$F/fail.$tag" 2>/dev/null || echo 0) + 1 )); echo "$c" > "$F/fail.$tag"
         log "$tag: attempt on account $n FAILED rc=$rc ($c/$MAX_FAIL) - see results/$tag.log, notebooks/${tag}_output.ipynb"
         [ "$c" -ge "$MAX_FAIL" ] && { touch "$F/failed.$tag"; log "$tag: PARKED as FAILED (fix, then rm $F/failed.$tag)"; } ;;
    esac
  done
  # 2. who runs what (sessions are named after the job tag)
  declare -A on_acct=() busy=()
  for n in $ACCOUNTS; do
    for s in $(acct_sessions "$n"); do on_acct[$s]=$n; busy[$n]=1; done
  done
  # an account our own runner is allocating on is busy too: before this fix two jobs were started on the same
  # account within one minute (19/12 21:19-21:21) because its session was not listed yet
  for f in "$F"/acct.*; do
    [ -f "$f" ] || continue
    t="${f##*/acct.}"
    if locked "$t"; then busy[$(cat "$f")]=1; else rm -f "$f"; fi
  done
  # 3. jobs: done / running elsewhere (watch it) / waiting (give it a free, rested account)
  all_done=1
  while read -r tag; do
    [ -z "$tag" ] || [[ "$tag" == \#* ]] && continue
    if job_done "$tag"; then
      [ -f "$F/done.$tag" ] || { touch "$F/done.$tag"; log "$tag: DONE"; }
      continue
    fi
    all_done=0
    [ -f "$F/failed.$tag" ] && continue
    if [ -n "${on_acct[$tag]+x}" ]; then
      locked "$tag" || { log "$tag: running on account ${on_acct[$tag]} (external runner) -> sidecar rescue"
                         watch_job "$tag" "${on_acct[$tag]}" < /dev/null & }
      continue
    fi
    locked "$tag" && continue                               # our runner is between steps (allocating/stopping)
    [ -f "$F/last.$tag" ] && continue                       # result not processed yet (next tick)
    for n in $ACCOUNTS; do
      [ -n "${busy[$n]+x}" ] && continue
      [ "$(cat "$F/cool.$n" 2>/dev/null || echo 0)" -gt "$now" ] && continue
      # an attempt on this account ended during this tick and its result is not processed yet (it may set a
      # cooldown): wait for the next tick
      grep -qs "^[0-9]* $n " "$F"/last.* && continue
      busy[$n]=1
      log "$tag: start on account $n (resume files: $(ls "results/$tag/resume" 2>/dev/null | grep -c '__'))"
      run_job "$tag" "$n" < /dev/null &
      sleep 5
      break
    done
  done < "$JOBS_FILE"
  unset on_acct busy
  [ "$all_done" = 1 ] && { log "ALL JOBS DONE"; break; }
  sleep "$TICK_S"
done
wait
