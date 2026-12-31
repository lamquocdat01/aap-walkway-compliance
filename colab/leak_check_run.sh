#!/usr/bin/env bash
# Run notebooks/leak_check.ipynb on the first Colab account that gets a GPU (inside the aap-colab container):
#   docker exec aap-colab bash leak_check_run.sh            # ACCOUNTS="2 3 4 5" to choose the profiles
# Result: results/leak_check/leak_summary.json (+ leak_pairs.csv, leak_pairs.html). rc 0 ok, 3 no GPU on any account.
set -uo pipefail
cd /workspace || exit 1
ACCOUNTS="${ACCOUNTS:-1 2 3 4 5}"
for n in $ACCOUNTS; do
  cfg=/workspace/colab-cli-config; [ "$n" = 1 ] || cfg="/workspace/colab-cli-config-$n"
  [ -f "$cfg/token.json" ] || { echo "[leak] account $n: no token, skip"; continue; }
  h="/tmp/acct$n"; mkdir -p "$h/.config"; ln -sfn "$cfg" "$h/.config/colab-cli"
  echo "[leak] account $n"
  HOME="$h" EXEC_TIMEOUT=3600 bash run_colab.sh notebooks/leak_check.ipynb; rc=$?
  [ "$rc" = 0 ] && { echo "[leak] done:"; cat results/leak_check/leak_summary.json; exit 0; }
  [ "$rc" = 3 ] || [ "$rc" = 5 ] || { echo "[leak] account $n failed rc=$rc (see notebooks/leak_check_output.ipynb)"; exit "$rc"; }
done
echo "[leak] no account had a GPU"; exit 3
