#!/usr/bin/env bash
# Download the full PPE-Unified dataset INSIDE the container (/data, not the repo) and compute per-class statistics.
#   docker exec -d aap-colab bash dataset_full_stats.sh     -> dataset_meta/stats_full.txt, dataset_meta/stats.json
set -uo pipefail
export KAGGLE_API_TOKEN="$(tr -d '\r\n ' < .kaggle_secrets/kaggle_api_token.txt)"
LOG=dataset_meta/stats_full.txt
mkdir -p /data dataset_meta
{
  echo "[$(date -u +%H:%M:%S)] download start"
  [ -f /data/v1.1/data.yaml ] || kaggle datasets download quocdatlam/ppe-unified-v1fix-v11 -p /data --unzip -q
  echo "[$(date -u +%H:%M:%S)] download done: $(du -sh /data | cut -f1)"
  python3 dataset_stats.py --root /data
  echo "[$(date -u +%H:%M:%S)] DONE"
} > "$LOG" 2>&1
