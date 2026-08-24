"""Fail-fast GPU verification; run only inside gcw_mjlab."""

import os
import sys

if os.environ.get("CONDA_DEFAULT_ENV") != "gcw_mjlab":
    raise SystemExit("activate the gcw_mjlab Conda environment first")

import torch

print(f"python={sys.executable}")
print(f"torch={torch.__version__} cuda_build={torch.version.cuda}")
print(f"cuda_available={torch.cuda.is_available()} visible_devices={torch.cuda.device_count()}")
if not torch.cuda.is_available():
    raise SystemExit("CUDA is unavailable")
for index in range(torch.cuda.device_count()):
    print(
        f"gpu={index} name={torch.cuda.get_device_name(index)} "
        f"capability={torch.cuda.get_device_capability(index)}"
    )
