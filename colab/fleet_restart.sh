#!/usr/bin/env bash
# Restart the scheduler with the current fleet.sh WITHOUT touching running jobs (run_colab.sh keeps its tag lock,
# so the new fleet.sh sees the job as running and does not start it twice).
#   docker exec aap-colab bash fleet_restart.sh
cd /workspace || exit 1
for p in /proc/[0-9]*; do
  c="$(tr '\0' ' ' < "$p/cmdline" 2>/dev/null)"
  case "$c" in "bash fleet_supervisor.sh"*|"bash fleet.sh"*|*"bash fleet.sh >"*) kill "${p#/proc/}" 2>/dev/null && echo "stopped ${p#/proc/}: $c";; esac
done
rm -f results/.fleet/supervisor.pid results/.fleet/fleet.pid
echo "stopped; start it again with:  docker exec -d aap-colab bash fleet_supervisor.sh"
