#!/usr/bin/env bash
set -euo pipefail

METHOD=${1:?Usage: run_math_common.sh <grpo|gdpo|papo-grpo> [Hydra overrides...]}
shift

case "$METHOD" in
    grpo|gdpo|papo-grpo) ;;
    *)
        echo "Unsupported method: $METHOD" >&2
        exit 2
        ;;
esac

REPO_ROOT=$(cd -- "$(dirname "${BASH_SOURCE[0]}")/../.." >/dev/null 2>&1 && pwd)

export PYTHONNOUSERSITE=1
export WANDB_MODE=${WANDB_MODE:-offline}
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}
export RAY_TMPDIR=${RAY_TMPDIR:-/tmp/verl-papo-ray-${USER:-tiger}}
export MATH_LENGTH_TARGET=${MATH_LENGTH_TARGET:-8000}
export MATH_CORRECTNESS_REWARD_SCALE=${MATH_CORRECTNESS_REWARD_SCALE:-1.0}
export MATH_LENGTH_REWARD_SCALE=${MATH_LENGTH_REWARD_SCALE:-1.0}
export MATH_FORMAT_REWARD_SCALE=${MATH_FORMAT_REWARD_SCALE:-0.0}

# Model candidates. Toggle the active block by moving the comments.
# MODEL_NAME=${MODEL_NAME:-deepseek-r1-distill-qwen-1.5b}
# MODEL_PATH=${MODEL_PATH:-/mlx_devbox/users/xiangchi.yuan/hf_cache/deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B}
# MAX_POSITION_EMBEDDINGS=${MAX_POSITION_EMBEDDINGS:-131072}

# MODEL_NAME=${MODEL_NAME:-qwen3-1.7b}
# MODEL_PATH=${MODEL_PATH:-/mlx_devbox/users/xiangchi.yuan/hf_cache/Qwen/Qwen3-1.7B}

MODEL_NAME=${MODEL_NAME:-qwen3-8b}
MODEL_PATH=${MODEL_PATH:-/mlx_devbox/users/xiangchi.yuan/hf_cache/modelscope/Qwen/Qwen3-8B}

MAX_POSITION_EMBEDDINGS=${MAX_POSITION_EMBEDDINGS:-40960}

TRAIN_FILE=${TRAIN_FILE:-"$REPO_ROOT/dataset/dapo17k_math500/train.parquet"}
VAL_FILE=${VAL_FILE:-"$REPO_ROOT/dataset/math_eval_mix/eval.parquet"}

NNODES=${NNODES:-1}
N_GPUS_PER_NODE=${N_GPUS_PER_NODE:-8}
TRAIN_BATCH_SIZE=${TRAIN_BATCH_SIZE:-512}
VAL_BATCH_SIZE=${VAL_BATCH_SIZE:-256}
PPO_MINI_BATCH_SIZE=${PPO_MINI_BATCH_SIZE:-64}
PPO_MICRO_BATCH_SIZE_PER_GPU=${PPO_MICRO_BATCH_SIZE_PER_GPU:-8}
MAX_PROMPT_LENGTH=${MAX_PROMPT_LENGTH:-1024}
MAX_RESPONSE_LENGTH=${MAX_RESPONSE_LENGTH:-12000}
MAX_MODEL_LEN=${MAX_MODEL_LEN:-$((MAX_PROMPT_LENGTH + MAX_RESPONSE_LENGTH))}
MAX_NUM_BATCHED_TOKENS=${MAX_NUM_BATCHED_TOKENS:-32768}
PPO_MAX_TOKEN_LEN_PER_GPU=${PPO_MAX_TOKEN_LEN_PER_GPU:-16384}
ENTROPY_CHUNK_SIZE=${ENTROPY_CHUNK_SIZE:-256}
ROLLOUT_N=${ROLLOUT_N:-4}
# ROLLOUT_N=${ROLLOUT_N:-16}
ROLLOUT_TP_SIZE=${ROLLOUT_TP_SIZE:-1}
ROLLOUT_GPU_MEMORY_UTILIZATION=${ROLLOUT_GPU_MEMORY_UTILIZATION:-0.6}
if [[ "$ROLLOUT_TP_SIZE" == "1" ]]; then
    VLLM_DISTRIBUTED_EXECUTOR_BACKEND=${VLLM_DISTRIBUTED_EXECUTOR_BACKEND:-uni}
else
    VLLM_DISTRIBUTED_EXECUTOR_BACKEND=${VLLM_DISTRIBUTED_EXECUTOR_BACKEND:-mp}
fi
# ACTOR_LR=${ACTOR_LR:-1e-6}
ACTOR_LR=${ACTOR_LR:-1e-5}
KL_LOSS_COEF=${KL_LOSS_COEF:-0.0005}
TOTAL_EPOCHS=${TOTAL_EPOCHS:-4}
SAVE_FREQ=${SAVE_FREQ:-200}
TEST_FREQ=${TEST_FREQ:-5}
VAL_BEFORE_TRAIN=${VAL_BEFORE_TRAIN:-True}

PROJECT_NAME=${PROJECT_NAME:-paper-gdpo-math-${MODEL_NAME}}
PAPO_AUXILIARY_BETA=${PAPO_AUXILIARY_BETA:-0.9}
if [[ "$METHOD" == "papo-grpo" ]]; then
    EXPERIMENT_NAME=${EXPERIMENT_NAME:-paper-n4-10e-4ep-math-${MODEL_NAME}-papo-grpo-beta${PAPO_AUXILIARY_BETA}}
else
    EXPERIMENT_NAME=${EXPERIMENT_NAME:-paper-n4-10e-4ep-math-${MODEL_NAME}-${METHOD}}
fi
CHECKPOINT_DIR=${CHECKPOINT_DIR:-"$REPO_ROOT/checkpoints/paper-math/$EXPERIMENT_NAME"}

for path in "$MODEL_PATH" "$TRAIN_FILE" "$VAL_FILE"; do
    if [[ ! -e "$path" ]]; then
        echo "Required path does not exist: $path" >&2
        exit 1
    fi
done

ALGORITHM=()
REWARD_MANAGER=naive
case "$METHOD" in
    grpo)
        ALGORITHM+=(algorithm.adv_estimator=grpo)
        ;;
    gdpo)
        ALGORITHM+=(
            algorithm.adv_estimator=gdpo
            '+algorithm.gdpo_reward_keys=["accuracy_reward","length_reward"]'
            '+algorithm.gdpo_reward_weights=[1.0,1.0]'
            +algorithm.gdpo_advantage_strategy=sum
        )
        REWARD_MANAGER=gdpo
        ;;
    papo-grpo)
        ALGORITHM+=(
            algorithm.adv_estimator=gdpo
            '+algorithm.gdpo_reward_keys=["accuracy_reward","length_reward"]'
            "+algorithm.gdpo_reward_weights=[1.0,${PAPO_AUXILIARY_BETA}]"
            +algorithm.gdpo_advantage_strategy=primary_aux_tanh
        )
        REWARD_MANAGER=gdpo
        ;;
esac

cd "$REPO_ROOT"

python -u -m verl.trainer.main_ppo \
    "${ALGORITHM[@]}" \
    algorithm.use_kl_in_reward=False \
    algorithm.kl_ctrl.kl_coef="$KL_LOSS_COEF" \
    +algorithm.filter_groups.enable=True \
    +algorithm.filter_groups.metric=seq_reward \
    data.train_files="$TRAIN_FILE" \
    data.val_files="$VAL_FILE" \
    data.train_batch_size="$TRAIN_BATCH_SIZE" \
    data.val_batch_size="$VAL_BATCH_SIZE" \
    data.max_prompt_length="$MAX_PROMPT_LENGTH" \
    data.max_response_length="$MAX_RESPONSE_LENGTH" \
    data.filter_overlong_prompts=True \
    data.truncation=error \
    actor_rollout_ref.model.path="$MODEL_PATH" \
    +actor_rollout_ref.model.override_config.max_position_embeddings="$MAX_POSITION_EMBEDDINGS" \
    actor_rollout_ref.model.use_remove_padding=True \
    actor_rollout_ref.model.enable_gradient_checkpointing=True \
    actor_rollout_ref.actor.optim.lr="$ACTOR_LR" \
    actor_rollout_ref.actor.ppo_mini_batch_size="$PPO_MINI_BATCH_SIZE" \
    actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu="$PPO_MICRO_BATCH_SIZE_PER_GPU" \
    actor_rollout_ref.actor.use_dynamic_bsz=True \
    actor_rollout_ref.actor.clip_ratio_low=0.2 \
    actor_rollout_ref.actor.clip_ratio_high=0.28 \
    actor_rollout_ref.actor.ppo_max_token_len_per_gpu="$PPO_MAX_TOKEN_LEN_PER_GPU" \
    actor_rollout_ref.actor.entropy_from_logits_with_chunking=True \
    actor_rollout_ref.actor.entropy_from_logits_chunk_size="$ENTROPY_CHUNK_SIZE" \
    actor_rollout_ref.actor.use_kl_loss=True \
    actor_rollout_ref.actor.kl_loss_coef="$KL_LOSS_COEF" \
    actor_rollout_ref.actor.kl_loss_type=mse \
    actor_rollout_ref.actor.fsdp_config.model_dtype=bfloat16 \
    actor_rollout_ref.actor.fsdp_config.dtype=bfloat16 \
    actor_rollout_ref.actor.fsdp_config.param_offload=False \
    actor_rollout_ref.actor.fsdp_config.optimizer_offload=False \
    actor_rollout_ref.rollout.name=vllm \
    actor_rollout_ref.rollout.dtype=bfloat16 \
    actor_rollout_ref.rollout.tensor_model_parallel_size="$ROLLOUT_TP_SIZE" \
    +actor_rollout_ref.rollout.engine_kwargs.vllm.distributed_executor_backend="$VLLM_DISTRIBUTED_EXECUTOR_BACKEND" \
    actor_rollout_ref.rollout.gpu_memory_utilization="$ROLLOUT_GPU_MEMORY_UTILIZATION" \
    actor_rollout_ref.rollout.max_num_batched_tokens="$MAX_NUM_BATCHED_TOKENS" \
    actor_rollout_ref.rollout.max_model_len="$MAX_MODEL_LEN" \
    actor_rollout_ref.rollout.n="$ROLLOUT_N" \
    actor_rollout_ref.rollout.enforce_eager=True \
    actor_rollout_ref.rollout.log_prob_use_dynamic_bsz=True \
    actor_rollout_ref.rollout.log_prob_max_token_len_per_gpu="$PPO_MAX_TOKEN_LEN_PER_GPU" \
    actor_rollout_ref.ref.log_prob_use_dynamic_bsz=True \
    actor_rollout_ref.ref.log_prob_max_token_len_per_gpu="$PPO_MAX_TOKEN_LEN_PER_GPU" \
    actor_rollout_ref.ref.fsdp_config.param_offload=True \
    reward.custom_reward_function.path="$REPO_ROOT/verl/utils/reward_score/math_acc_length.py" \
    reward.custom_reward_function.name=compute_score \
    reward.reward_manager.name="$REWARD_MANAGER" \
    trainer.balance_batch=True \
    trainer.logger='["console","wandb"]' \
    trainer.project_name="$PROJECT_NAME" \
    trainer.experiment_name="$EXPERIMENT_NAME" \
    trainer.n_gpus_per_node="$N_GPUS_PER_NODE" \
    trainer.nnodes="$NNODES" \
    trainer.val_before_train="$VAL_BEFORE_TRAIN" \
    trainer.save_freq="$SAVE_FREQ" \
    trainer.test_freq="$TEST_FREQ" \
    trainer.default_local_dir="$CHECKPOINT_DIR" \
    trainer.total_epochs="$TOTAL_EPOCHS" \
    trainer.use_v1=False \
    "$@"
