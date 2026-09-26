# PAPO

PAPO is a multi-reward reinforcement learning training pipeline built on VERL. It uses GDPO-style multi-reward advantage estimation with a sign-aware fusion strategy: the primary reward preserves the task objective, while an auxiliary reward improves properties such as response length or format.

## Quick Start

The example below trains on a mathematical reasoning task with DeepSeek-R1-Distill-Qwen-1.5B, the DAPO-Math dataset, and eight GPUs.

### 1. Clone the repository

```bash
git clone https://github.com/xiangchi-yuan/papo.git
cd papo
```

### 2. Set up the environment

Install PyTorch, vLLM, Ray, and Flash Attention according to your CUDA environment, then install the bundled VERL package:

```bash
cd verl
pip install -e .
pip install flash-attn --no-build-isolation
cd ..
```

Python 3.10 or 3.11 is recommended. Make sure that your GPU, CUDA, PyTorch, and vLLM versions are compatible.

### 3. Prepare the model and datasets

Set a Hugging Face cache directory and choose the base model. Never commit access tokens, API keys, or machine-specific absolute paths:

```bash
export HF_HOME=/path/to/huggingface-cache
export BASE_MODEL=deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B
```

Generate the math training and validation data:

```bash
python verl-GDPO/dataset/dapo17k_math500/process.py \
  --local-dir verl-GDPO/dataset/dapo17k_math500
python verl-GDPO/dataset/math_eval_mix/process.py \
  --local-dir verl-GDPO/dataset/math_eval_mix
```

The following files should be available afterward:

```text
verl-GDPO/dataset/dapo17k_math500/train.parquet
verl-GDPO/dataset/math_eval_mix/eval.parquet
```

### 4. Configure and launch PAPO-GRPO

The entrypoint is [`verl-GDPO/train-script-math/grpo-variant/papo-grpo.sh`](./verl-GDPO/train-script-math/grpo-variant/papo-grpo.sh). Override the defaults with environment variables as needed:

```bash
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export N_GPUS=8
export BASE_MODEL=deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B
export GDPO_AUXILIARY_BETA=0.5
export WANDB_MODE=offline

bash verl-GDPO/train-script-math/grpo-variant/papo-grpo.sh
```

Important parameters:

- `GDPO_PRIMARY_REWARD=correctness`: primary reward for answer correctness.
- `GDPO_AUXILIARY_REWARD=length`: auxiliary reward for response length.
- `GDPO_AUXILIARY_BETA`: auxiliary reward weight; defaults to `0.5`.
- `ADVATANGE_MERGE=primary_aux_tanh`: PAPO's sign-aware advantage fusion strategy.

Training logs are printed to the console and recorded to Weights & Biases in offline mode by default. Checkpoints are saved under `verl-GDPO/results/`.

### 5. Adjust the training scale

If you run out of GPU memory, reduce the rollout count and micro-batch size:

```bash
N_GPUS=4 \
ROLLOUT_N=4 \
PPO_MICRO_BATCH_SIZE=4 \
GDPO_AUXILIARY_BETA=0.25 \
bash verl-GDPO/train-script-math/grpo-variant/papo-grpo.sh
```

## PAPO Configuration

PAPO reuses VERL's `main_ppo` entrypoint. The essential configuration is:

```text
algorithm.adv_estimator=gdpo
algorithm.gdpo_advantage_strategy=primary_aux_tanh
algorithm.gdpo_primary_reward=correctness
algorithm.gdpo_auxiliary_reward=length
algorithm.gdpo_auxiliary_beta=0.5
```

Set `algorithm.gdpo_advantage_strategy=sum` to run standard GDPO, or use `grpo` to run the GRPO baseline.

## Repository Layout

- `verl/`: VERL and the PAPO/GDPO implementation.
- `verl-GDPO/`: training scripts, data preprocessing, and math-task configurations.
- `verl-GDPO/verl/trainer/ppo/core_algos.py`: advantage estimation and PAPO fusion logic.
- `verl-GDPO/verl/utils/reward_score/math_acc_length.py`: math correctness and length rewards.

## Notes

- Confirm that the model, training data, and validation data exist before launching a run.
- Do not commit Hugging Face tokens, W&B keys, or machine-specific user directories to the repository or its history.
- PAPO-GRPO is configured for single-node multi-GPU training by default. Adjust the batch size, parallelism, and vLLM memory utilization for different hardware.
