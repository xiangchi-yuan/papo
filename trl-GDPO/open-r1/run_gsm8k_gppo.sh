export HOME="/mlx_devbox/users/xiangchi.yuan"
export HF_HOME="/mlx_devbox/users/xiangchi.yuan/hf_cache"
export HF_DATASETS_CACHE="/mlx_devbox/users/xiangchi.yuan/hf_cache/datasets"
export GSM8K_LOCAL_DIR="/mlx_devbox/users/xiangchi.yuan/hf_cache/datasets/openai_gsm8k_main"
export XDG_CACHE_HOME="/tmp/${USER}/xdg_cache"
export TRITON_CACHE_DIR="/tmp/${USER}/triton_cache"
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"
export WANDB_DIR="/mlx_devbox/users/xiangchi.yuan/wandb"
export WANDB_CONFIG_DIR="/mlx_devbox/users/xiangchi.yuan/.config/wandb"
export WANDB_CACHE_DIR="/mlx_devbox/users/xiangchi.yuan/.cache/wandb"
export WANDB_DATA_DIR="/mlx_devbox/users/xiangchi.yuan/.local/share/wandb"
export WANDB_API_KEY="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"

if [ -z "${WANDB_API_KEY:-}" ]; then
    export WANDB_MODE="${WANDB_MODE:-offline}"
else
    export WANDB_MODE="${WANDB_MODE:-online}"
fi
mkdir -p "$XDG_CACHE_HOME" "$WANDB_DIR" "$WANDB_CONFIG_DIR" "$WANDB_CACHE_DIR" "$WANDB_DATA_DIR"
mkdir -p "$TRITON_CACHE_DIR"

export MASTER_PORT=${MASTER_PORT:-$(python - <<'PY'
import socket

with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
    sock.bind(("", 0))
    print(sock.getsockname()[1])
PY
)}

ACCELERATE_LOG_LEVEL=info \
    accelerate launch --config_file recipes/accelerate_configs/zero3.yaml \
    --main_process_port "$MASTER_PORT" \
    src/open_r1/gsm8k.py --config recipes/Qwen2.5-1.5B-Instruct/gppo_gsm8k/config.yaml \
    --vllm_mode colocate
