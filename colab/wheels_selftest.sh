#!/usr/bin/env bash
# Offline install test of kaggle_resume/wheels/whl in a clean Python 3.13 (like Kaggle), WITHOUT network.
# torch/torchvision are preinstalled on Kaggle, so they are given here as "already satisfied" via a constraint-free
# stub: we only check that every OTHER requirement resolves from the folder.
#   (host) docker run --rm --network none -v D:/CODE/aap-walkway-compliance/colab:/w python:3.13-slim bash /w/wheels_selftest.sh
cd /w || exit 1
W=kaggle_resume/wheels/whl
# torch is preinstalled on Kaggle: provide it here as a fake installed distribution so the resolver accepts it
SP="$(python3 -c 'import site; print(site.getsitepackages()[0])')"
for p in torch:2.11.0 torchvision:0.26.0 triton:3.6.0; do
  n="${p%%:*}"; v="${p##*:}"; d="$SP/$n-$v.dist-info"; mkdir -p "$d"
  printf 'Metadata-Version: 2.1\nName: %s\nVersion: %s\n' "$n" "$v" > "$d/METADATA"; echo pip > "$d/INSTALLER"; : > "$d/RECORD"
done
pip install --no-index --find-links "$W" --dry-run ultralytics==8.4.249 pycocotools "rfdetr[train]==1.13.2" > /tmp/out 2>&1
rc=$?
grep -E 'ERROR|Would install' /tmp/out | cut -c1-600
echo "exit=$rc"
