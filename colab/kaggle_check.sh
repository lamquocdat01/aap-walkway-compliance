#!/usr/bin/env bash
# Kaggle connectivity check (run inside the colab-cli container): token, dataset access, own kernels and GPU quota.
#   docker exec aap-colab bash kaggle_check.sh [owner/dataset]
set -uo pipefail
export KAGGLE_API_TOKEN="$(tr -d '\r\n ' < .kaggle_secrets/kaggle_api_token.txt)"
DS="${1:-quocdatlam/ppe-unified-v1fix-v11}"
command -v kaggle >/dev/null || pip install -q kaggle
kaggle --version
echo "--- search ppe-unified"
kaggle datasets list -s ppe-unified 2>&1 | head -8
echo "--- dataset $DS"
kaggle datasets files "$DS" 2>&1 | head -12
echo "--- token owner"
kaggle config view 2>&1 | grep -i -E "username|user" | head -3
echo "--- my kernels"
kaggle kernels list --mine --page-size 30 2>&1 | head -30
echo "--- kernels of the dataset owner (T4/T5 runs with best.pt / predictions)"
kaggle kernels list --user "${DS%%/*}" --page-size 40 2>&1 | grep -i -E "ref|t4|t5|ppe|rfdetr|rtdetr|yolo" | head -40
