#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) <year> NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

set -euo pipefail

# Primary-aware PPO: compute primary/auxiliary GAE independently, then apply
# the sign-aware tanh merge before the final mini-batch advantage whitening.
export WANDB_MODE="${WANDB_MODE:-offline}"
export HF_HOME="${HF_HOME:-/mlx_devbox/users/xiangchi.yuan/hf_cache}"

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}"
export N_GPUS="${N_GPUS:-8}"
export ROLLOUT_TP_SIZE="${ROLLOUT_TP_SIZE:-1}"
export VLLM_ATTENTION_BACKEND="${VLLM_ATTENTION_BACKEND:-XFORMERS}"

# All the env variables below are set to 0 by default.
export WITHLENGTH="${WITHLENGTH:-0}"
export REFINEDREWARD="${REFINEDREWARD:-0}"
export COARSEREWARD="${COARSEREWARD:-0}"
export STRICTMATCH="${STRICTMATCH:-0}"
export CORRECTMAX1="${CORRECTMAX1:-0}"
export MAX1STEP30MAX3="${MAX1STEP30MAX3:-0}"
export SCHEDULEREWARD="${SCHEDULEREWARD:-0}"
export SCHEDULELENGTH="${SCHEDULELENGTH:-0}"

export DATA_DIR="${DATA_DIR:-/mlx_devbox/users/xiangchi.yuan/playground/GDPO/verl-GDPO/dataset/rlla_4k}"
export TRAIN_FILE="${TRAIN_FILE:-$DATA_DIR/train.parquet}"
export VAL_FILE="${VAL_FILE:-$DATA_DIR/test.parquet}"
export BASE_MODEL="${BASE_MODEL:-/mlx_devbox/users/xiangchi.yuan/hf_cache/modelscope/Qwen/Qwen2.5-7B-Instruct}"
export EXPERIMENT_NAME="${EXPERIMENT_NAME:-qwen2.5-7B-PPPO-b0.5-tool}"
export CKPT_DIR="${CKPT_DIR:-/mlx_devbox/users/xiangchi.yuan/playground/GDPO/verl-GDPO/results/pppo0.5_7b}"
export PPO_PRIMARY_REWARD="${PPO_PRIMARY_REWARD:-correctness}"
export PPO_AUXILIARY_REWARD="${PPO_AUXILIARY_REWARD:-format}"
export PPO_AUXILIARY_BETA="${PPO_AUXILIARY_BETA:-0.5}"

export RAY_USAGE_STATS_ENABLED=0
export RAY_DISABLE_DOCKER_CPU_WARNING=1

if [[ ! -f "$TRAIN_FILE" || ! -f "$VAL_FILE" ]]; then
    echo "Missing parquet data"
    echo "  TRAIN_FILE=$TRAIN_FILE"
    echo "  VAL_FILE=$VAL_FILE"
    exit 1
fi

python3 -u -m verl.trainer.main_ppo \
    algorithm.adv_estimator=gae_dual \
    algorithm.gdpo_advantage_strategy=primary_aux_tanh \
    algorithm.gdpo_primary_reward="$PPO_PRIMARY_REWARD" \
    algorithm.gdpo_auxiliary_reward="$PPO_AUXILIARY_REWARD" \
    algorithm.gdpo_auxiliary_beta="$PPO_AUXILIARY_BETA" \
    data.train_files="$TRAIN_FILE" \
    data.val_files="$VAL_FILE" \
    data.train_batch_size=512 \
    data.val_batch_size=128 \
    data.max_prompt_length=2048 \
    data.max_response_length=1024 \
    actor_rollout_ref.model.path="$BASE_MODEL" \
    actor_rollout_ref.actor.optim.lr=1e-6 \
    actor_rollout_ref.model.use_remove_padding=True \
    actor_rollout_ref.model.enable_gradient_checkpointing=True \
    actor_rollout_ref.actor.ppo_mini_batch_size=128 \
    actor_rollout_ref.actor.use_dynamic_bsz=True \
    actor_rollout_ref.actor.ppo_max_token_len_per_gpu=16384 \
    actor_rollout_ref.actor.use_kl_loss=False \
    actor_rollout_ref.actor.kl_loss_coef=0.001 \
    actor_rollout_ref.actor.kl_loss_type=low_var_kl \
    actor_rollout_ref.actor.fsdp_config.param_offload=False \
    actor_rollout_ref.actor.fsdp_config.grad_offload=False \
    actor_rollout_ref.actor.fsdp_config.optimizer_offload=False \
    actor_rollout_ref.rollout.tensor_model_parallel_size="$ROLLOUT_TP_SIZE" \
    actor_rollout_ref.rollout.name=vllm \
    actor_rollout_ref.rollout.gpu_memory_utilization=0.5 \
    actor_rollout_ref.rollout.n=1 \
    actor_rollout_ref.ref.fsdp_config.param_offload=True \
    critic.optim.lr=1e-5 \
    critic.model.path="$BASE_MODEL" \
    critic.model.use_remove_padding=True \
    critic.model.enable_gradient_checkpointing=True \
    critic.dual_value_heads=True \
    critic.value_loss_primary_weight=0.5 \
    critic.value_loss_auxiliary_weight=0.5 \
    critic.ppo_mini_batch_size=128 \
    critic.use_dynamic_bsz=True \
    critic.ppo_max_token_len_per_gpu=32768 \
    critic.model.fsdp_config.param_offload=True \
    critic.model.fsdp_config.grad_offload=True \
    critic.model.fsdp_config.optimizer_offload=True \
    algorithm.kl_ctrl.kl_coef=0.0 \
    trainer.critic_warmup=0 \
    trainer.logger="['console','wandb']" \
    trainer.project_name=Var_inspect \
    trainer.experiment_name="$EXPERIMENT_NAME" \
    trainer.n_gpus_per_node="$N_GPUS" \
    trainer.nnodes=1 \
    trainer.save_freq=-1 \
    trainer.test_freq=5 \
    trainer.default_local_dir="$CKPT_DIR" \
    trainer.total_epochs=20
