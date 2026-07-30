#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/../.." && pwd)"
source "${ROOT_DIR}/env_deepseek_r1_1_5b.sh"

export WANDB_MODE="${WANDB_MODE:-offline}"

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}"
export N_GPUS="${N_GPUS:-8}"
export ROLLOUT_TP_SIZE="${ROLLOUT_TP_SIZE:-1}"
export VLLM_ATTENTION_BACKEND="${VLLM_ATTENTION_BACKEND:-XFORMERS}"

export DATA_DIR="${DATA_DIR:-${ROOT_DIR}/dataset/dapo17k_math500}"
export TRAIN_FILE="${TRAIN_FILE:-${DATA_DIR}/train.parquet}"
export EVAL_DIR="${EVAL_DIR:-${ROOT_DIR}/dataset/math_eval_mix}"
export VAL_FILE="${VAL_FILE:-${EVAL_DIR}/eval.parquet}"
export BASE_MODEL="${BASE_MODEL:-/mlx_devbox/users/xiangchi.yuan/hf_cache/deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B}"
export TASK_NAME="${TASK_NAME:-math}"
export MODEL_NAME="${MODEL_NAME:-deepseek-r1-distill-qwen-1.5b}"
export DATASET_NAME="${DATASET_NAME:-dapo17k-math500}"
export METHOD_NAME="${METHOD_NAME:-papo-grpo}"
export MAX_PROMPT_LENGTH="${MAX_PROMPT_LENGTH:-2048}"
export MAX_RESPONSE_LENGTH="${MAX_RESPONSE_LENGTH:-8192}"
export MAX_MODEL_LEN="${MAX_MODEL_LEN:-$((MAX_PROMPT_LENGTH + MAX_RESPONSE_LENGTH))}"
export MAX_POSITION_EMBEDDINGS="${MAX_POSITION_EMBEDDINGS:-131072}"
export FSDP_LAYER_CLS="${FSDP_LAYER_CLS:-Qwen2DecoderLayer}"
export ROLLOUT_N="${ROLLOUT_N:-8}"
export PPO_MICRO_BATCH_SIZE="${PPO_MICRO_BATCH_SIZE:-8}"
export USE_REMOVE_PADDING="${USE_REMOVE_PADDING:-False}"

# PAPO-GRPO uses the GDPO multi-reward implementation with the PAPO advantage merge.
export GDPO_PRIMARY_REWARD="${GDPO_PRIMARY_REWARD:-correctness}"
export GDPO_AUXILIARY_REWARD="${GDPO_AUXILIARY_REWARD:-length}"
export GDPO_AUXILIARY_BETA="${GDPO_AUXILIARY_BETA:-0.5}"
export ADVATANGE_MERGE="${ADVATANGE_MERGE:-primary_aux_tanh}"
export MATH_LENGTH_TARGET="${MATH_LENGTH_TARGET:-4000}"
export MATH_CORRECTNESS_REWARD_SCALE="${MATH_CORRECTNESS_REWARD_SCALE:-1.0}"
export MATH_LENGTH_REWARD_SCALE="${MATH_LENGTH_REWARD_SCALE:-1.0}"
export MATH_FORMAT_REWARD_SCALE="${MATH_FORMAT_REWARD_SCALE:-0.0}"

export WANDB_PROJECT="${WANDB_PROJECT:-papo-${TASK_NAME}-${MODEL_NAME}}"
export WANDB_RUN_GROUP="${WANDB_RUN_GROUP:-${METHOD_NAME}}"
export WANDB_TAGS="${WANDB_TAGS:-${TASK_NAME},${MODEL_NAME},${DATASET_NAME},${METHOD_NAME}}"
export EXPERIMENT_NAME="${EXPERIMENT_NAME:-${TASK_NAME}-${MODEL_NAME}-${METHOD_NAME}-beta${GDPO_AUXILIARY_BETA}}"
export CKPT_DIR="${CKPT_DIR:-${ROOT_DIR}/results/${TASK_NAME}/${MODEL_NAME}/${METHOD_NAME}/beta${GDPO_AUXILIARY_BETA}}"

export RAY_USAGE_STATS_ENABLED="${RAY_USAGE_STATS_ENABLED:-0}"
export RAY_DISABLE_DOCKER_CPU_WARNING="${RAY_DISABLE_DOCKER_CPU_WARNING:-1}"
export RAY_TMPDIR="${RAY_TMPDIR:-/tmp/verl-gdpo-ray-${USER:-tiger}}"

if [[ ! -f "$TRAIN_FILE" || ! -f "$VAL_FILE" ]]; then
    echo "Missing math parquet data"
    echo "  TRAIN_FILE=$TRAIN_FILE"
    echo "  VAL_FILE=$VAL_FILE"
    echo "Generate train data with:"
    echo "  python3 ${ROOT_DIR}/dataset/dapo17k_math500/process.py --local-dir $DATA_DIR"
    echo "Generate eval data with:"
    echo "  python3 ${ROOT_DIR}/dataset/math_eval_mix/process.py --local-dir $EVAL_DIR"
    exit 1
fi

cd "$ROOT_DIR"

python3 -u -m verl.trainer.main_ppo \
    algorithm.adv_estimator=gdpo \
    algorithm.gdpo_advantage_strategy="$ADVATANGE_MERGE" \
    algorithm.gdpo_primary_reward="$GDPO_PRIMARY_REWARD" \
    algorithm.gdpo_auxiliary_reward="$GDPO_AUXILIARY_REWARD" \
    algorithm.gdpo_auxiliary_beta="$GDPO_AUXILIARY_BETA" \
    data.train_files="$TRAIN_FILE" \
    data.val_files="$VAL_FILE" \
    data.train_batch_size=128 \
    data.val_batch_size=32 \
    data.max_prompt_length="$MAX_PROMPT_LENGTH" \
    data.max_response_length="$MAX_RESPONSE_LENGTH" \
    actor_rollout_ref.model.path="$BASE_MODEL" \
    +actor_rollout_ref.model.override_config.max_position_embeddings="$MAX_POSITION_EMBEDDINGS" \
    actor_rollout_ref.actor.optim.lr=1e-6 \
    actor_rollout_ref.model.use_remove_padding="$USE_REMOVE_PADDING" \
    actor_rollout_ref.actor.ppo_mini_batch_size=32 \
    actor_rollout_ref.actor.ppo_micro_batch_size="$PPO_MICRO_BATCH_SIZE" \
    +actor_rollout_ref.actor.fsdp_config.wrap_policy.transformer_layer_cls_to_wrap="$FSDP_LAYER_CLS" \
    actor_rollout_ref.actor.use_dynamic_bsz=True \
    actor_rollout_ref.actor.use_kl_loss=False \
    actor_rollout_ref.actor.kl_loss_coef=0.001 \
    actor_rollout_ref.actor.kl_loss_type=low_var_kl \
    actor_rollout_ref.model.enable_gradient_checkpointing=True \
    actor_rollout_ref.actor.fsdp_config.param_offload=False \
    actor_rollout_ref.actor.fsdp_config.grad_offload=False \
    actor_rollout_ref.actor.fsdp_config.optimizer_offload=False \
    actor_rollout_ref.rollout.tensor_model_parallel_size="$ROLLOUT_TP_SIZE" \
    actor_rollout_ref.rollout.name=vllm \
    actor_rollout_ref.rollout.gpu_memory_utilization=0.6 \
    actor_rollout_ref.rollout.max_num_batched_tokens="$MAX_MODEL_LEN" \
    actor_rollout_ref.rollout.n="$ROLLOUT_N" \
    actor_rollout_ref.ref.fsdp_config.param_offload=True \
    +actor_rollout_ref.ref.fsdp_config.wrap_policy.transformer_layer_cls_to_wrap="$FSDP_LAYER_CLS" \
    algorithm.kl_ctrl.kl_coef=0.001 \
    trainer.critic_warmup=0 \
    trainer.logger="['console','wandb']" \
    trainer.project_name="$WANDB_PROJECT" \
    trainer.experiment_name="$EXPERIMENT_NAME" \
    trainer.n_gpus_per_node="$N_GPUS" \
    trainer.nnodes=1 \
    trainer.save_freq=-1 \
    trainer.save_final_ckpt=True \
    trainer.test_freq=5 \
    trainer.default_local_dir="$CKPT_DIR" \
    trainer.total_epochs=3 \
    actor_rollout_ref.rollout.dtype=float16 \
    +actor_rollout_ref.actor.fsdp_config.model_dtype=fp16
