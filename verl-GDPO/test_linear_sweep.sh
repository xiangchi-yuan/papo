#!/usr/bin/env bash
set -euo pipefail

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export PYTHONNOUSERSITE=1
export CUDA_LAUNCH_BLOCKING="${CUDA_LAUNCH_BLOCKING:-1}"

DTYPE="${DTYPE:-float16}"
HIDDEN_SIZE="${HIDDEN_SIZE:-1536}"
VOCAB_SIZE="${VOCAB_SIZE:-151936}"
BATCH_SIZES="${BATCH_SIZES:-1 2 3 4 5 7 8 16 24 32 64 128 256}"

export DTYPE HIDDEN_SIZE VOCAB_SIZE BATCH_SIZES

python -u - <<'PY'
import os

import torch
import torch.nn.functional as F

if not torch.cuda.is_available():
    raise RuntimeError("CUDA is not available in this GPU worker shell")

dtype_name = os.environ["DTYPE"]
try:
    dtype = getattr(torch, dtype_name)
except AttributeError as exc:
    raise ValueError(f"Unsupported DTYPE: {dtype_name}") from exc

hidden_size = int(os.environ["HIDDEN_SIZE"])
vocab_size = int(os.environ["VOCAB_SIZE"])
batch_sizes = [int(value) for value in os.environ["BATCH_SIZES"].split()]

print("torch:", torch.__version__)
print("torch CUDA:", torch.version.cuda)
print("GPU:", torch.cuda.get_device_name(0))
print("dtype:", dtype)
print("hidden_size:", hidden_size)
print("vocab_size:", vocab_size)
print("batch_sizes:", batch_sizes)

weight = torch.randn(
    vocab_size,
    hidden_size,
    dtype=dtype,
    device="cuda",
)

for batch_size in batch_sizes:
    print(f"Testing F.linear with input shape ({batch_size}, {hidden_size})...", flush=True)
    inputs = torch.randn(
        batch_size,
        hidden_size,
        dtype=dtype,
        device="cuda",
    )
    output = F.linear(inputs, weight)
    torch.cuda.synchronize()
    print(
        f"OK: input=({batch_size}, {hidden_size}) "
        f"output={tuple(output.shape)} finite={torch.isfinite(output).all().item()}",
        flush=True,
    )
    del inputs, output

print("All F.linear shapes passed.")
PY
