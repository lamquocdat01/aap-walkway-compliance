#!/usr/bin/env bash
# List run_colab / run_until_done / colab processes in this container (the slim image has no ps).
for p in /proc/[0-9]*; do
  c="$(tr '\0' ' ' < "$p/cmdline" 2>/dev/null)"
  case "$c" in *fleet*|*watch_session*|*run_colab*|*run_until_done*|*bin/colab*) echo "${p#/proc/} $c";; esac
done
