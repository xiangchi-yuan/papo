#!/usr/bin/env bash
set -euo pipefail

METHOD=${1:?Usage: run_tool_ppo_common.sh <ppo|papo-ppo> [Hydra overrides...]}
shift

case "$METHOD" in
    ppo|papo-ppo) ;;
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
export HF_HOME=${HF_HOME:-/mlx_devbox/users/xiangchi.yuan/hf_cache}
export WHEN2TOOL_BUDGET_OFFSET=${WHEN2TOOL_BUDGET_OFFSET:-1.0}
export WHEN2TOOL_ACCURACY_REWARD_SCALE=${WHEN2TOOL_ACCURACY_REWARD_SCALE:-1.0}
export WHEN2TOOL_AUX_REWARD_SCALE=${WHEN2TOOL_AUX_REWARD_SCALE:-1.0}

MODEL_NAME=${MODEL_NAME:-qwen3-8b}
MODEL_PATH=${MODEL_PATH:-/mlx_devbox/users/xiangchi.yuan/hf_cache/modelscope/Qwen/Qwen3-8B}
CRITIC_MODEL_PATH=${CRITIC_MODEL_PATH:-$MODEL_PATH}
MAX_POSITION_EMBEDDINGS=${MAX_POSITION_EMBEDDINGS:-40960}

TRAIN_FILE=${TRAIN_FILE:-"$REPO_ROOT/dataset/when2tool/verl_mix/train.parquet"}
VAL_FILE=${VAL_FILE:-"$REPO_ROOT/dataset/when2tool/verl_mix/test.parquet"}
TOOL_CONFIG=${TOOL_CONFIG:-"$REPO_ROOT/examples/papo_tool/config/when2tool_tools.yaml"}

NNODES=${NNODES:-1}
N_GPUS_PER_NODE=${N_GPUS_PER_NODE:-8}
TRAIN_BATCH_SIZE=${TRAIN_BATCH_SIZE:-256}
VAL_BATCH_SIZE=${VAL_BATCH_SIZE:-150}
PPO_MINI_BATCH_SIZE=${PPO_MINI_BATCH_SIZE:-32}
PPO_MICRO_BATCH_SIZE_PER_GPU=${PPO_MICRO_BATCH_SIZE_PER_GPU:-8}
CRITIC_PPO_MICRO_BATCH_SIZE_PER_GPU=${CRITIC_PPO_MICRO_BATCH_SIZE_PER_GPU:-$PPO_MICRO_BATCH_SIZE_PER_GPU}
MAX_PROMPT_LENGTH=${MAX_PROMPT_LENGTH:-4096}
MAX_RESPONSE_LENGTH=${MAX_RESPONSE_LENGTH:-2048}
MAX_MODEL_LEN=${MAX_MODEL_LEN:-$((MAX_PROMPT_LENGTH + MAX_RESPONSE_LENGTH))}
MAX_NUM_BATCHED_TOKENS=${MAX_NUM_BATCHED_TOKENS:-16384}
PPO_MAX_TOKEN_LEN_PER_GPU=${PPO_MAX_TOKEN_LEN_PER_GPU:-8192}
ENTROPY_CHUNK_SIZE=${ENTROPY_CHUNK_SIZE:-256}
ROLLOUT_N=${ROLLOUT_N:-1}
ROLLOUT_TP_SIZE=${ROLLOUT_TP_SIZE:-1}
ROLLOUT_GPU_MEMORY_UTILIZATION=${ROLLOUT_GPU_MEMORY_UTILIZATION:-0.6}
MAX_ASSISTANT_TURNS=${MAX_ASSISTANT_TURNS:-5}
MAX_USER_TURNS=${MAX_USER_TURNS:-4}
MAX_TOOL_RESPONSE_LENGTH=${MAX_TOOL_RESPONSE_LENGTH:-2048}
ENABLE_THINKING=${ENABLE_THINKING:-False}
if [[ "$ROLLOUT_TP_SIZE" == "1" ]]; then
    VLLM_DISTRIBUTED_EXECUTOR_BACKEND=${VLLM_DISTRIBUTED_EXECUTOR_BACKEND:-uni}
else
    VLLM_DISTRIBUTED_EXECUTOR_BACKEND=${VLLM_DISTRIBUTED_EXECUTOR_BACKEND:-mp}
fi

ACTOR_LR=${ACTOR_LR:-1e-5}
CRITIC_LR=${CRITIC_LR:-1e-5}
KL_LOSS_COEF=${KL_LOSS_COEF:-0.0005}
TOTAL_EPOCHS=${TOTAL_EPOCHS:-40}
SAVE_FREQ=${SAVE_FREQ:-1000}
TEST_FREQ=${TEST_FREQ:-5}
VAL_BEFORE_TRAIN=${VAL_BEFORE_TRAIN:-True}

PROJECT_NAME=${PROJECT_NAME:-papo-when2tool-${MODEL_NAME}-ppo}
PAPO_AUXILIARY_BETA=${PAPO_AUXILIARY_BETA:-0.3}
if [[ "$METHOD" == "papo-ppo" ]]; then
    EXPERIMENT_NAME=${EXPERIMENT_NAME:-when2tool-${WHEN2TOOL_BUDGET_OFFSET}off-${MODEL_NAME}-${ACTOR_LR}-${TOTAL_EPOCHS}epoch-papo-ppo-beta${PAPO_AUXILIARY_BETA}}
else
    EXPERIMENT_NAME=${EXPERIMENT_NAME:-when2tool-${WHEN2TOOL_BUDGET_OFFSET}off-${MODEL_NAME}-${ACTOR_LR}-${TOTAL_EPOCHS}epoch-ppo}
fi
CHECKPOINT_DIR=${CHECKPOINT_DIR:-"$REPO_ROOT/checkpoints/papo-when2tool-ppo/$EXPERIMENT_NAME"}
export EXPERIMENT_NAME

for path in "$MODEL_PATH" "$CRITIC_MODEL_PATH" "$TRAIN_FILE" "$VAL_FILE" "$TOOL_CONFIG"; do
    if [[ ! -e "$path" ]]; then
        echo "Required path does not exist: $path" >&2
        exit 1
    fi
done

ALGORITHM=(
    '+algorithm.reward_logging_keys=["accuracy_reward","tool_efficiency_reward"]'
    +algorithm.reward_logging_detailed=False
)
CRITIC=()
case "$METHOD" in
    ppo)
        ALGORITHM+=(algorithm.adv_estimator=gae)
        CRITIC+=(critic.dual_value_heads=False critic.model.value_num_labels=1)
        ;;
    papo-ppo)
        ALGORITHM+=(
            algorithm.adv_estimator=gae_dual
            '+algorithm.gdpo_reward_keys=["accuracy_reward","tool_efficiency_reward"]'
            "+algorithm.gdpo_reward_weights=[1.0,${PAPO_AUXILIARY_BETA}]"
            +algorithm.gdpo_advantage_strategy=primary_aux_tanh
        )
        CRITIC+=(
            critic.dual_value_heads=True
            critic.value_loss_primary_weight=0.5
            critic.value_loss_auxiliary_weight=0.5
            critic.model.value_num_labels=2
        )
        ;;
esac

cd "$REPO_ROOT"

python -u -m verl.trainer.main_ppo \
    "${ALGORITHM[@]}" \
    algorithm.use_kl_in_reward=False \
    algorithm.kl_ctrl.kl_coef="$KL_LOSS_COEF" \
    data.train_files="$TRAIN_FILE" \
    data.val_files="$VAL_FILE" \
    data.train_batch_size="$TRAIN_BATCH_SIZE" \
    data.val_batch_size="$VAL_BATCH_SIZE" \
    data.max_prompt_length="$MAX_PROMPT_LENGTH" \
    data.max_response_length="$MAX_RESPONSE_LENGTH" \
    data.filter_overlong_prompts=False \
    data.truncation=error \
    +data.apply_chat_template_kwargs.enable_thinking="$ENABLE_THINKING" \
    data.continuous_token.enable=True \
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
    actor_rollout_ref.rollout.multi_turn.enable=True \
    actor_rollout_ref.rollout.multi_turn.tool_config_path="$TOOL_CONFIG" \
    actor_rollout_ref.rollout.multi_turn.max_assistant_turns="$MAX_ASSISTANT_TURNS" \
    actor_rollout_ref.rollout.multi_turn.max_user_turns="$MAX_USER_TURNS" \
    actor_rollout_ref.rollout.multi_turn.max_parallel_calls=1 \
    actor_rollout_ref.rollout.multi_turn.max_tool_response_length="$MAX_TOOL_RESPONSE_LENGTH" \
    actor_rollout_ref.rollout.multi_turn.tool_response_truncate_side=middle \
    actor_rollout_ref.rollout.multi_turn.format=hermes \
    actor_rollout_ref.rollout.log_prob_use_dynamic_bsz=True \
    actor_rollout_ref.rollout.log_prob_max_token_len_per_gpu="$PPO_MAX_TOKEN_LEN_PER_GPU" \
    actor_rollout_ref.ref.log_prob_use_dynamic_bsz=True \
    actor_rollout_ref.ref.log_prob_max_token_len_per_gpu="$PPO_MAX_TOKEN_LEN_PER_GPU" \
    actor_rollout_ref.ref.fsdp_config.param_offload=True \
    critic.model.path="$CRITIC_MODEL_PATH" \
    +critic.model.override_config.max_position_embeddings="$MAX_POSITION_EMBEDDINGS" \
    critic.model.use_remove_padding=True \
    critic.model.enable_gradient_checkpointing=True \
    critic.optim.lr="$CRITIC_LR" \
    critic.ppo_mini_batch_size="$PPO_MINI_BATCH_SIZE" \
    critic.ppo_micro_batch_size_per_gpu="$CRITIC_PPO_MICRO_BATCH_SIZE_PER_GPU" \
    critic.use_dynamic_bsz=True \
    critic.ppo_max_token_len_per_gpu="$PPO_MAX_TOKEN_LEN_PER_GPU" \
    critic.fsdp.model_dtype=bfloat16 \
    critic.fsdp.dtype=bfloat16 \
    critic.fsdp.param_offload=True \
    critic.fsdp.optimizer_offload=True \
    "${CRITIC[@]}" \
    reward.custom_reward_function.path="$REPO_ROOT/verl/utils/reward_score/when2tool.py" \
    reward.custom_reward_function.name=compute_score \
    reward.reward_manager.name=naive \
    trainer.balance_batch=True \
    trainer.critic_warmup=0 \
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
