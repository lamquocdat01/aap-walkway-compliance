"""Connectivity check for the Colab runtime: GPU, and reachability of Kaggle (dataset source)."""
import subprocess
import urllib.request

import torch

print("cuda:", torch.cuda.is_available(), "|", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "-")
print(subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"],
                     capture_output=True, text=True).stdout.strip())
print("torch", torch.__version__)
try:
    code = urllib.request.urlopen("https://www.kaggle.com/api/v1/datasets/list?search=ppe-unified", timeout=15).status
    print("kaggle api reachable from colab: HTTP", code)
except Exception as e:
    print("kaggle api from colab:", repr(e)[:120])
