#!/usr/bin/env bash
# Why did a job attempt end?  bash diag.sh <tag> [lines]
t="$1"; n="${2:-25}"
echo "== tail of results/$t.log"
tail -c 6000 "results/$t.log" | tr '\r' '\n' | grep -a -v -E '^\s*$|keyring|backend|pypi.org' | tail -n "$n" | cut -c1-220
echo "== fleet.log tail"; tail -n 4 results/fleet.log
echo "== fleet.stdout tail"; tail -n 4 results/fleet.stdout 2>/dev/null
echo "== pid files"
for f in results/.fleet/*.pid; do
  [ -f "$f" ] || continue
  p="$(cat "$f")"
  echo "$f $p: $(tr '\0' ' ' < "/proc/$p/cmdline" 2>/dev/null || echo GONE) $(grep -s State "/proc/$p/status")"
done
echo "heartbeat age: $(( $(date +%s) - $(cat results/.fleet/heartbeat 2>/dev/null || echo 0) )) s"
echo "== dates"; date -u
