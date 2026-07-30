#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR=$(cd -- "$(dirname "${BASH_SOURCE[0]}")" >/dev/null 2>&1 && pwd)

export WANDB_MODE=offline

METHODS=(
    papo-grpo
    gdpo
    grpo
)

for method in "${METHODS[@]}"; do
    case "$method" in
        papo-grpo)
            script="$SCRIPT_DIR/run_papo_grpo_math.sh"
            default_experiment="math-${MODEL_NAME:-deepseek-r1-distill-qwen-1.5b}-papo-grpo-beta${PAPO_AUXILIARY_BETA:-0.5}"
            ;;
        gdpo)
            script="$SCRIPT_DIR/run_gdpo_math.sh"
            default_experiment="math-${MODEL_NAME:-deepseek-r1-distill-qwen-1.5b}-gdpo"
            ;;
        grpo)
            script="$SCRIPT_DIR/run_grpo_math.sh"
            default_experiment="math-${MODEL_NAME:-deepseek-r1-distill-qwen-1.5b}-grpo"
            ;;
    esac

    echo "Starting ${method} with WANDB_MODE=${WANDB_MODE}"
    EXPERIMENT_NAME="${EXPERIMENT_NAME_PREFIX:-}${default_experiment}" "$script" "$@"
    echo "Finished ${method}"
done
