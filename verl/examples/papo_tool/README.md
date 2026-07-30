# PAPO Tool Training

This directory migrates the tool/RLLA training entrypoints from
`../verl-GDPO` into the current `GDPO/verl` environment, using the same
wrapper layout as `examples/papo_math`.

## Scripts

```bash
examples/papo_tool/run_grpo_tool.sh
examples/papo_tool/run_gdpo_tool.sh
examples/papo_tool/run_papo_grpo_tool.sh
```

All wrappers call `run_tool_common.sh` and accept Hydra overrides after the
script command.

## Defaults

- Data: `dataset/rlla_4k/train.parquet` and `dataset/rlla_4k/test.parquet`
- Reward: `verl/utils/reward_score/rlla.py`
- Model: `/mlx_devbox/users/xiangchi.yuan/hf_cache/modelscope/Qwen/Qwen3-8B`
- Rollout: vLLM, `ROLLOUT_TP_SIZE=1`, `ROLLOUT_N=4`
- Lengths: `MAX_PROMPT_LENGTH=2048`, `MAX_RESPONSE_LENGTH=1024`
- Runtime: `PYTHONNOUSERSITE=1`, `WANDB_MODE=offline`, short `RAY_TMPDIR`

The old `verl-GDPO` scripts defaulted to Qwen2.5-7B for most tool runs. This
migration defaults to Qwen3-8B because it is available in the current `verl`
environment. Override `MODEL_PATH` and `MODEL_NAME` to run another local model.

## Examples

```bash
cd /mlx_devbox/users/xiangchi.yuan/playground/GDPO/verl

bash examples/papo_tool/run_gdpo_tool.sh

MODEL_PATH=/path/to/model MODEL_NAME=my-model \
  bash examples/papo_tool/run_grpo_tool.sh

VAL_BEFORE_TRAIN=False TEST_FREQ=50 SAVE_FREQ=100 \
  bash examples/papo_tool/run_papo_grpo_tool.sh
```

`SAVE_FREQ` must be positive if the final checkpoint should be saved. With
`SAVE_FREQ=100`, checkpoints are saved every 100 steps and at the final step.

## Method Mapping

- `grpo`: standard GRPO with total score from the tool reward.
- `gdpo`: decouples `accuracy_reward` and `format_reward`, then sums the
  normalized advantages.
- `papo-grpo`: decouples the same two reward dimensions, then uses the
  `primary_aux_tanh` fusion used by the migrated math scripts.

The old `train_gppo.sh` maps to `run_papo_grpo_tool.sh`. The old
`train_advppo.sh` and `train_pppo.sh` used the legacy fork's `gae_dual`
estimator, which is not present in the current `GDPO/verl` checkout.

## Runtime Notes

Do not force `VLLM_ATTENTION_BACKEND=XFORMERS` in this environment unless you
are testing that backend specifically. vLLM V1 with xFormers flash attention can
fail during rollout with:

```text
RuntimeError: Paged KV cache block size must be divisible by 256
```

The scripts leave the attention backend unset by default so vLLM can choose a
compatible backend for the current node.
