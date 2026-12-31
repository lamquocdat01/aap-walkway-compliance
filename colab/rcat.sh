#!/usr/bin/env bash
# Print a small remote file of a running session (read-only):  docker exec <ctr> bash rcat.sh <session> <remote_file>
t="/tmp/rcat_$$"
timeout "${T:-25}" colab download -s "$1" "$2" "$t" >/dev/null 2>&1 && cat "$t"
rm -f "$t"
