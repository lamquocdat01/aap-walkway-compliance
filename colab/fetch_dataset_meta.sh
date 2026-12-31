#!/usr/bin/env bash
# Download only the small metadata files of PPE-Unified (cards, errata, manifests, data.yaml), not the 3.9 GB images.
#   docker exec aap-colab bash fetch_dataset_meta.sh   -> colab/dataset_meta/
set -uo pipefail
export KAGGLE_API_TOKEN="$(tr -d '\r\n ' < .kaggle_secrets/kaggle_api_token.txt)"
DS="${1:-quocdatlam/ppe-unified-v1fix-v11}"
OUT=dataset_meta; mkdir -p "$OUT"
for f in README.md ERRATA.md SHA256SUMS.txt \
         v1.1/DATASET_CARD.md v1.1/FIXES.csv v1.1/data.yaml v1.1/manifest.csv \
         v1fix/DATASET_CARD.md v1fix/data.yaml v1fix/manifest.csv; do
  d="$OUT/$(dirname "$f")"; mkdir -p "$d"
  kaggle datasets download "$DS" -f "$f" -p "$d" -q --force >/dev/null 2>&1 || { echo "MISSING $f"; continue; }
  b="$(basename "$f")"; [ -f "$d/$b.zip" ] && { python3 -m zipfile -e "$d/$b.zip" "$d" && rm -f "$d/$b.zip"; }
  echo "ok $f ($(wc -c < "$d/$b") bytes)"
done
