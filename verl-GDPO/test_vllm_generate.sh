#!/usr/bin/env bash
set -euo pipefail

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export PYTHONNOUSERSITE=1
export CUDA_LAUNCH_BLOCKING="${CUDA_LAUNCH_BLOCKING:-1}"
export VLLM_ATTENTION_BACKEND="${VLLM_ATTENTION_BACKEND:-XFORMERS}"

MODEL_PATH="${MODEL_PATH:-/mlx_devbox/users/xiangchi.yuan/hf_cache/modelscope/Qwen/Qwen2.5-7B-Instruct}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-3072}"
GPU_MEMORY_UTILIZATION="${GPU_MEMORY_UTILIZATION:-0.6}"
MAX_TOKENS="${MAX_TOKENS:-32}"

if [[ ! -d "$MODEL_PATH" ]]; then
    echo "Model directory does not exist: $MODEL_PATH" >&2
    exit 1
fi

export MODEL_PATH MAX_MODEL_LEN GPU_MEMORY_UTILIZATION MAX_TOKENS

python -u - <<'PY'
import os

import torch
import vllm
from vllm import LLM, SamplingParams

if not torch.cuda.is_available():
    raise RuntimeError("CUDA is not available in this GPU worker shell")

model_path = os.environ["MODEL_PATH"]
max_model_len = int(os.environ["MAX_MODEL_LEN"])
gpu_memory_utilization = float(os.environ["GPU_MEMORY_UTILIZATION"])
max_tokens = int(os.environ["MAX_TOKENS"])

print("torch:", torch.__version__)
print("torch CUDA:", torch.version.cuda)
print("vLLM:", vllm.__version__)
print("GPU:", torch.cuda.get_device_name(0))
print("model:", model_path)
print("Initializing standalone vLLM...")

llm = LLM(
    model=model_path,
    dtype="bfloat16",
    enforce_eager=True,
    max_model_len=max_model_len,
    gpu_memory_utilization=gpu_memory_utilization,
)

print("Running standalone vLLM generation...")
outputs = llm.generate(
    ["Solve 1 + 1."],
    SamplingParams(max_tokens=max_tokens, temperature=0),
    use_tqdm=False,
)

torch.cuda.synchronize()
print("vLLM generation OK:", repr(outputs[0].outputs[0].text))
PY
