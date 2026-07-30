# SPDX-FileCopyrightText: Copyright (c) <year> NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

export WANDB_API_KEY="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"
export WANDB_MODE="${WANDB_MODE:-offline}"
export HF_TOKEN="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"
export HF_HOME="/mlx_devbox/users/xiangchi.yuan/hf_cache"

export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}
export N_GPUS=${N_GPUS:-8}
export ROLLOUT_TP_SIZE=${ROLLOUT_TP_SIZE:-1}
export VLLM_ATTENTION_BACKEND=${VLLM_ATTENTION_BACKEND:-XFORMERS}

export DATA_DIR="${DATA_DIR:-/mlx_devbox/users/xiangchi.yuan/playground/GDPO/verl-GDPO/dataset/dapo17k_math500}"
export TRAIN_FILE="${TRAIN_FILE:-$DATA_DIR/train.parquet}"
export VAL_FILE="${VAL_FILE:-$DATA_DIR/test.parquet}"
export BASE_MODEL="${BASE_MODEL:-/mlx_devbox/users/xiangchi.yuan/hf_cache/modelscope/Qwen/Qwen2.5-7B-Instruct}"
export EXPERIMENT_NAME="${EXPERIMENT_NAME:-qwen2.5-7B-GPPO0.5-dapo17k}"
export CKPT_DIR="${CKPT_DIR:-/mlx_devbox/users/xiangchi.yuan/playground/GDPO/verl-GDPO/results/gppo0.5_math_7b}"

# Math reward: primary=answer accuracy(correctness), auxiliary=binary response length.
export GDPO_PRIMARY_REWARD="${GDPO_PRIMARY_REWARD:-correctness}"
export GDPO_AUXILIARY_REWARD="${GDPO_AUXILIARY_REWARD:-length}"
export GDPO_AUXILIARY_BETA="${GDPO_AUXILIARY_BETA:-0.5}"
export ADVATANGE_MERGE="${ADVATANGE_MERGE:-primary_aux_tanh}"
export MATH_LENGTH_TARGET="${MATH_LENGTH_TARGET:-2048}"
export MATH_CORRECTNESS_REWARD_SCALE="${MATH_CORRECTNESS_REWARD_SCALE:-1.0}"
export MATH_LENGTH_REWARD_SCALE="${MATH_LENGTH_REWARD_SCALE:-1.0}"
export MATH_FORMAT_REWARD_SCALE="${MATH_FORMAT_REWARD_SCALE:-0.0}"

export RAY_USAGE_STATS_ENABLED=0
export RAY_DISABLE_DOCKER_CPU_WARNING=1

if [[ ! -f "$TRAIN_FILE" || ! -f "$VAL_FILE" ]]; then
    echo "Missing math parquet data"
    echo "  TRAIN_FILE=$TRAIN_FILE"
    echo "  VAL_FILE=$VAL_FILE"
    echo "Generate it with:"
    echo "  python3 dataset/dapo17k_math500/process.py --local-dir $DATA_DIR"
    exit 1
fi

python3 -u -m verl.trainer.main_ppo \
    algorithm.adv_estimator=gdpo \
    algorithm.gdpo_advantage_strategy=$ADVATANGE_MERGE \
    algorithm.gdpo_primary_reward=$GDPO_PRIMARY_REWARD \
    algorithm.gdpo_auxiliary_reward=$GDPO_AUXILIARY_REWARD \
    algorithm.gdpo_auxiliary_beta=$GDPO_AUXILIARY_BETA \
    data.train_files=$TRAIN_FILE \
    data.val_files=$VAL_FILE \
    data.train_batch_size=256 \
    data.val_batch_size=128 \
    data.max_prompt_length=2048 \
    data.max_response_length=4096 \
    actor_rollout_ref.model.path=$BASE_MODEL \
    actor_rollout_ref.actor.optim.lr=1e-6 \
    actor_rollout_ref.model.use_remove_padding=True \
    actor_rollout_ref.actor.ppo_mini_batch_size=64 \
    actor_rollout_ref.actor.use_dynamic_bsz=True \
    actor_rollout_ref.actor.use_kl_loss=False \
    actor_rollout_ref.actor.kl_loss_coef=0.001 \
    actor_rollout_ref.actor.kl_loss_type=low_var_kl \
    actor_rollout_ref.model.enable_gradient_checkpointing=True \
    actor_rollout_ref.actor.fsdp_config.param_offload=False \
    actor_rollout_ref.actor.fsdp_config.grad_offload=False \
    actor_rollout_ref.actor.fsdp_config.optimizer_offload=False \
    actor_rollout_ref.rollout.tensor_model_parallel_size=$ROLLOUT_TP_SIZE \
    actor_rollout_ref.rollout.name=vllm \
    actor_rollout_ref.rollout.gpu_memory_utilization=0.6 \
    actor_rollout_ref.rollout.n=4 \
    actor_rollout_ref.ref.fsdp_config.param_offload=True \
    algorithm.kl_ctrl.kl_coef=0.001 \
    trainer.critic_warmup=0 \
    trainer.logger=['console','wandb'] \
    trainer.project_name=multi_reward-math \
    trainer.experiment_name=$EXPERIMENT_NAME \
    trainer.n_gpus_per_node=$N_GPUS \
    trainer.nnodes=1 \
    trainer.save_freq=-1 \
    trainer.save_final_ckpt=True \
    trainer.test_freq=5 \
    trainer.default_local_dir=$CKPT_DIR \
    trainer.total_epochs=3
