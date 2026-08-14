# When2Tool GRPO, GDPO, and PAPO

These entrypoints replace the math experiment with the official When2Tool
benchmark from "LLM Agents Already Know When to Call Tools - Even Without
Reasoning". Rollouts use veRL's multi-turn `tool_agent` and execute the
benchmark tools instead of scoring a textual tool-call imitation.

## Scripts

```bash
examples/papo_tool/run_grpo_tool.sh
examples/papo_tool/run_gdpo_tool.sh
examples/papo_tool/run_papo_grpo_tool.sh
examples/papo_tool/run_all_online.sh
```

All wrappers call `run_tool_common.sh` and accept Hydra overrides after the
script command. `run_all_online.sh` is retained as a compatibility entrypoint
and runs PAPO, equal-sum GDPO, then scalar-sum GRPO. All Tool entrypoints force
W&B offline mode.

## Reward

The default main experiment uses:

```text
R_pri = 1[answer correct]
R_aux = max(0, 1 - N_call / (B + 1))
R_sum = R_pri + R_aux
```

`N_call` is the number of calls actually dispatched by the agent loop. It is
not inferred from output text. `B` is one for single-hop tasks and the number
of expected steps (three in the official data) for multi-hop tasks.

For a single-hop task:

| Behavior | R_pri | R_aux | R_sum |
| --- | ---: | ---: | ---: |
| Wrong answer, zero calls | 0 | 1 | 1 |
| Correct answer, one call | 1 | 0.5 | 1.5 |

Set `WHEN2TOOL_BUDGET_OFFSET=0` for the stronger conflict ablation
`max(0, 1 - N_call / B)`.

## Method Mapping

- `grpo`: optimize the scalar `R_sum`.
- `gdpo`: normalize `accuracy_reward` and `tool_efficiency_reward`
  independently, then combine them with equal sum.
- `papo-grpo`: use the same two dimensions with PAPO
  `primary_aux_tanh` fusion. `PAPO_AUXILIARY_BETA` defaults to `1.0`.

GDPO and PAPO retain post-fusion prompt-group whitening:

```text
A_final_i = GroupNorm_uid(A_fused_i)
```

The mean and sample standard deviation are computed over rollouts sharing the
same prompt `uid`. No statistics are shared across prompts in the train batch,
and response token count does not weight the normalization.

All three methods log the same component curves to W&B:

```text
train/reward/accuracy_reward/{mean,std,min,max}
train/reward/tool_efficiency_reward/{mean,std,min,max}
train/tool_calls/mean
train/tool_calls_per_budget/mean
val/reward/accuracy_reward
val/reward/tool_efficiency_reward
val/tool_calls/mean
val/tool_calls_per_budget/mean
```

The validation values are means over the complete configured test split. The
When2Tool sets `algorithm.reward_logging_detailed=False`, so `val-core/*`,
`val-aux/*`, and `gdpo/*` metrics are not sent to W&B.

For paper-style behavior metrics, evaluate checkpoints with one command:

```bash
bash examples/papo_tool/eval_all_checkpoints.sh
```

The evaluator prints `Accuracy`, `Avg Tool Calls`, and `Calls / Budget` for
each checkpoint. Validation dumps are written to a temporary directory and
removed automatically; set `KEEP_EVAL_FILES=1 OUTPUT_ROOT=<dir>` to retain them.

## Data Preparation

The checked-in processor converts the official Hugging Face parquet into the
schema required by veRL and writes the global tool configuration. The default
Tool experiments use mixed single-hop and multi-hop data:

```bash
PYTHONNOUSERSITE=1 python dataset/when2tool/process.py \
  --source-dir dataset/when2tool/single_hop \
  --mix-source-dir dataset/when2tool/multi_hop \
  --output-dir dataset/when2tool/verl_mix
```

For the single-hop hard-only experiment:

```bash
PYTHONNOUSERSITE=1 python dataset/when2tool/process.py --difficulty hard

TRAIN_FILE="$PWD/dataset/when2tool/verl/train_hard.parquet" \
VAL_FILE="$PWD/dataset/when2tool/verl/test_hard.parquet" \
  bash examples/papo_tool/run_papo_grpo_tool.sh
```

The full easy/medium/hard splits are the default because learning the
tool-necessity boundary requires both tool-unnecessary and tool-necessary
examples.

## Defaults

- Data: `dataset/when2tool/verl_mix/train.parquet` and `test.parquet`
- Reward: `verl/utils/reward_score/when2tool.py`
- Tools: the 33 functions in `config/when2tool_tools.yaml`
- Model: local `Qwen3-1.7B`
- Rollout: vLLM multi-turn agent loop, `ROLLOUT_N=4`
- Lengths: `MAX_RESPONSE_LENGTH=2048`, tool responses capped at 2048
- Tool limits: five assistant turns, four tool-response turns
- Qwen thinking: disabled by default with `ENABLE_THINKING=False`
- Runtime: `PYTHONNOUSERSITE=1`, `WANDB_MODE=offline`, short `RAY_TMPDIR`

Each row uses `extra_info.tool_selection` to expose only the tools available in
that benchmark environment. Corpus and other sample-specific state are passed
through `tools_kwargs`.

## Examples

```bash
cd /mlx_devbox/users/xiangchi.yuan/playground/when2tool/verl

bash examples/papo_tool/run_gdpo_tool.sh

MODEL_PATH=/path/to/model MODEL_NAME=my-model \
  bash examples/papo_tool/run_grpo_tool.sh

VAL_BEFORE_TRAIN=False TEST_FREQ=50 SAVE_FREQ=100 \
  bash examples/papo_tool/run_papo_grpo_tool.sh
```

`SAVE_FREQ` must be positive if the final checkpoint should be saved. With
`SAVE_FREQ=100`, checkpoints are saved every 100 steps and at the final step.

## Runtime Notes

The official `CodeExecutorEnv` is wrapped in a restricted subprocess with AST,
CPU, memory, timeout, import, and builtin limits. This preserves the benchmark
programs while preventing model-generated code from directly accessing host
files or processes.

The scripts use `trainer.use_v1=False`; the current legacy trainer still uses
`AgentLoopManager` for multi-turn rollout and does not require the optional
`transfer_queue` package.
