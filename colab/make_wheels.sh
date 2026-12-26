#!/usr/bin/env bash
# Kaggle kernels of this account have NO internet (phone not verified): pip cannot install anything there.
# Build an offline wheel set for Kaggle's image (Python 3.13, linux x86_64, torch preinstalled) and pack it as a
# private dataset folder kaggle_resume/wheels/.  docker exec aap-colab bash make_wheels.sh   -> results/wheels.log
cd /workspace || exit 1
exec > results/wheels.log 2>&1
D=kaggle_resume/wheels; rm -rf "$D"; mkdir -p "$D/whl"
PKGS="ultralytics==8.4.249 rfdetr[train]==1.13.2 pycocotools"
# torch/torchvision/numpy etc. are already in the Kaggle image: keep Kaggle's builds, fetch everything else
pip download -q --only-binary=:all: --python-version 3.13 --platform manylinux2014_x86_64 \
  --platform manylinux_2_17_x86_64 --platform manylinux_2_28_x86_64 --platform any --implementation cp \
  -d "$D/whl" $PKGS
echo "rc=$?"
# drop the big CUDA/torch wheels: Kaggle already has torch with CUDA
rm -f "$D"/whl/torch-* "$D"/whl/torchvision-* "$D"/whl/nvidia_cu* "$D"/whl/nvidia_nccl* "$D"/whl/nvidia_nvjitlink* \
  "$D"/whl/nvidia_nvtx* "$D"/whl/nvidia_cusparselt* "$D"/whl/nvidia_cufile* "$D"/whl/triton-*   # keep nvidia_ml_py
ls "$D/whl" | wc -l; du -sh "$D/whl"
printf '{"title": "aap-offline-wheels", "id": "trungdngl/aap-offline-wheels", "licenses": [{"name": "CC0-1.0"}]}\n' \
  > "$D/dataset-metadata.json"
echo DONE
