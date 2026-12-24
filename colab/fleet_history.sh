#!/usr/bin/env bash
# Scheduler history: starts, quota hits, failures, finished jobs (+ is the scheduler alive?)
echo "== scheduler processes"
bash procs.sh | grep -E 'fleet' || echo "  (none!)"
echo "== events"
grep -a -E 'start on|out of GPU|FAILED|DONE|ended rc|PARKED|exiting|FINALIZED' results/fleet.log | tail -n "${1:-40}"
