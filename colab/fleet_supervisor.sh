#!/usr/bin/env bash
# Keep fleet.sh alive: it died silently once (19/12 ~14:35, no error in its log). Restarts it with a heartbeat check;
# fleet.sh itself is idempotent (tag locks, existing sessions are watched, finished jobs are skipped).
#   docker exec -d aap-colab bash fleet_supervisor.sh       (only one instance: guarded by a lock)
cd /workspace || exit 1
# single instance by pid file (an flock fd would be inherited by every job started below and outlive us)
P=results/.fleet/supervisor.pid
if [ -f "$P" ] && kill -0 "$(cat "$P")" 2>/dev/null && grep -q fleet_supervisor "/proc/$(cat "$P")/cmdline" 2>/dev/null
then echo "supervisor already running (pid $(cat "$P"))"; exit 0; fi
echo $$ > "$P"
while :; do
  echo "[sup $(date -u '+%m-%d %H:%M:%S')] start fleet.sh" >> results/fleet.log
  bash fleet.sh 7>&- 8>&- >> results/fleet.stdout 2>&1
  rc=$?
  if grep -q "ALL JOBS DONE" <(tail -3 results/fleet.log); then
    echo "[sup $(date -u '+%m-%d %H:%M:%S')] fleet finished - writing results/compare" >> results/fleet.log
    python3 compare_with_t4.py --out results/compare >> results/fleet.log 2>&1
    echo "[sup $(date -u '+%m-%d %H:%M:%S')] FINALIZED" >> results/fleet.log
    break
  fi
  echo "[sup $(date -u '+%m-%d %H:%M:%S')] fleet.sh exited rc=$rc - restart in 60 s" >> results/fleet.log
  sleep 60
done
