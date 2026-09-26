# PAPO

PAPO 是基于 VERL 的多奖励强化学习训练流程。当前实现通过 GDPO 的多奖励优势计算，将主奖励与辅助奖励进行符号感知融合：主奖励用于保持任务目标，辅助奖励用于改善长度或格式等训练属性。

## 启动流程

下面以数学推理任务为例。默认配置使用 DeepSeek-R1-Distill-Qwen-1.5B、DAPO-Math 数据和 8 张 GPU。

### 1. 获取代码

```bash
git clone https://github.com/xiangchi-yuan/papo.git
cd papo
```

### 2. 创建环境

请根据 CUDA 版本安装 PyTorch、vLLM、Ray 和 Flash Attention，然后安装仓库中的 VERL：

```bash
cd verl
pip install -e .
pip install flash-attn --no-build-isolation
cd ..
```

建议使用 Python 3.10/3.11，并确认 GPU、CUDA、PyTorch 和 vLLM 版本相互兼容。

### 3. 准备模型与数据

准备 Hugging Face 模型缓存目录，并设置模型路径。不要把 token、API key 或本机绝对路径提交到仓库：

```bash
export HF_HOME=/path/to/huggingface-cache
export BASE_MODEL=deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B
```

生成数学训练集和验证集：

```bash
python verl-GDPO/dataset/dapo17k_math500/process.py \
  --local-dir verl-GDPO/dataset/dapo17k_math500
python verl-GDPO/dataset/math_eval_mix/process.py \
  --local-dir verl-GDPO/dataset/math_eval_mix
```

应生成：

```text
verl-GDPO/dataset/dapo17k_math500/train.parquet
verl-GDPO/dataset/math_eval_mix/eval.parquet
```

### 4. 配置并启动 PAPO-GRPO

启动脚本为 [`verl-GDPO/train-script-math/grpo-variant/papo-grpo.sh`](./verl-GDPO/train-script-math/grpo-variant/papo-grpo.sh)。运行前可覆盖默认配置：

```bash
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export N_GPUS=8
export BASE_MODEL=deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B
export GDPO_AUXILIARY_BETA=0.5
export WANDB_MODE=offline

bash verl-GDPO/train-script-math/grpo-variant/papo-grpo.sh
```

核心参数：

- `GDPO_PRIMARY_REWARD=correctness`：答案正确性主奖励。
- `GDPO_AUXILIARY_REWARD=length`：回答长度辅助奖励。
- `GDPO_AUXILIARY_BETA`：辅助奖励权重，默认 `0.5`。
- `ADVATANGE_MERGE=primary_aux_tanh`：PAPO 的符号感知优势融合策略。

训练日志默认输出到 console，并以 offline 模式记录到 W&B；checkpoint 默认保存到 `verl-GDPO/results/` 下。

### 5. 调整训练规模

显存不足时可降低 rollout 数量和 micro batch：

```bash
N_GPUS=4 \
ROLLOUT_N=4 \
PPO_MICRO_BATCH_SIZE=4 \
GDPO_AUXILIARY_BETA=0.25 \
bash verl-GDPO/train-script-math/grpo-variant/papo-grpo.sh
```

## PAPO 的核心配置

PAPO 复用 VERL 的 `main_ppo` 入口，核心配置如下：

```text
algorithm.adv_estimator=gdpo
algorithm.gdpo_advantage_strategy=primary_aux_tanh
algorithm.gdpo_primary_reward=correctness
algorithm.gdpo_auxiliary_reward=length
algorithm.gdpo_auxiliary_beta=0.5
```

将 `algorithm.gdpo_advantage_strategy` 改为 `sum` 可运行标准 GDPO；使用 `grpo` 可运行 GRPO 基线。

## 目录说明

- `verl/`：VERL 训练框架及 PAPO/GDPO 相关实现。
- `verl-GDPO/`：训练脚本、数据处理脚本和数学任务配置。
- `verl-GDPO/verl/trainer/ppo/core_algos.py`：优势计算与 PAPO 融合逻辑。
- `verl-GDPO/verl/utils/reward_score/math_acc_length.py`：数学正确性与长度奖励。

## 注意事项

- 首次运行前确认模型、训练集和验证集路径都存在。
- 不要在 shell 脚本、README 或 git 历史中写入 Hugging Face token、W&B key 和本机用户目录。
- PAPO-GRPO 默认面向单节点多 GPU 训练；不同硬件需要相应调整 batch size、并行度和 vLLM 显存占用。
