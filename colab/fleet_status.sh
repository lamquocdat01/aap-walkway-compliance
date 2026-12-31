#!/usr/bin/env bash
# Status of fleet.sh: per job runs done, last synced epoch, account cooldowns, last log lines.
#   docker exec aap-colab bash fleet_status.sh
cd /workspace || exit 1
F=results/.fleet; now=$(date +%s)
echo "== jobs  ($(date -u +%H:%M:%S) UTC)"
grep -v '^#' fleet_jobs.txt | while read -r t; do
  [ -z "$t" ] && continue
  ep="$(cat results/"$t"/resume/*.epoch 2>/dev/null | head -1)"
  st="waiting"; [ -f "$F/done.$t" ] && st="DONE"; [ -f "$F/failed.$t" ] && st="FAILED"
  flock -n "$F/locks/$t" true 2>/dev/null || st="running"
  printf '  %-16s %-8s last synced epoch: %s\n' "$t" "$st" "${ep:--}"
done
echo "== accounts"
for n in 1 2 3 4 5; do
  c="$(cat "$F/cool.$n" 2>/dev/null || echo 0)"
  [ "$c" -gt "$now" ] && echo "  account $n resting until $(date -u -d "@$c" +%H:%M) UTC" || echo "  account $n available"
done
echo "== rescue / runner events (last per job)"
for f in results/h*.log; do
  [ -f "$f" ] || continue
  printf '  %-26s %s\n' "$(basename "$f" .log)" \
    "$(tr '\r' '\n' < "$f" | grep -a -E '^\[(watch|run|until) ' | tail -1)"
done
echo "== fleet.log"; tail -n "${1:-12}" results/fleet.log 2>/dev/null
