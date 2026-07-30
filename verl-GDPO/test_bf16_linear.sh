#!/usr/bin/env bash
set -euo pipefail

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export PYTHONNOUSERSITE=1
export CUDA_LAUNCH_BLOCKING="${CUDA_LAUNCH_BLOCKING:-1}"

python -u - <<'PY'
import torch
import torch.nn.functional as F

if not torch.cuda.is_available():
    raise RuntimeError("CUDA is not available in this GPU worker shell")

print("torch:", torch.__version__)
print("torch CUDA:", torch.version.cuda)
print("GPU:", torch.cuda.get_device_name(0))

x = torch.randn(8, 3584, dtype=torch.bfloat16, device="cuda")
w = torch.randn(152064, 3584, dtype=torch.bfloat16, device="cuda")

print("x:", x.shape, x.dtype, x.device, x.stride(), x.is_contiguous())
print("w:", w.shape, w.dtype, w.device, w.stride(), w.is_contiguous())
print("Running BF16 F.linear...")

y = F.linear(x, w)
torch.cuda.synchronize()

print("BF16 F.linear OK:", y.shape, y.dtype)
print("Output is finite:", torch.isfinite(y).all().item())
PY
