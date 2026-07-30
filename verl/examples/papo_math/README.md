# Math GRPO, GDPO, and PAPO

These scripts migrate the math experiments from `verl-GDPO` to the current
veRL trainer and vLLM integration.

## Entrypoints

```bash
conda activate verl
export PYTHONNOUSERSITE=1

examples/papo_math/run_grpo_math.sh
examples/papo_math/run_gdpo_math.sh
examples/papo_math/run_papo_grpo_math.sh
```

Paper-style entrypoints:

```bash
examples/papo_math/run_paper_grpo_math.sh
examples/papo_math/run_paper_gdpo_math.sh
examples/papo_math/run_paper_papo_grpo_math.sh
```

The paper-style scripts set the math reasoning hyperparameters from GDPO
Appendix E where they are supported by this trainer: train batch 512, PPO mini
batch 64, prompt length 1024, response length 8000, rollout `n=16`,
`clip_ratio_high=0.28`, `kl_loss_coef=0.0005`, and `kl_loss_type=mse`.
They also pass `algorithm.filter_groups.enable=True` and
`algorithm.filter_groups.metric=seq_reward`, but the current legacy
`RayPPOTrainer` path does not consume `filter_groups`; strict paper dynamic
sampling requires implementing that trainer logic.

By default, the scripts use the migrated parquet files under `dataset/` and
the local Qwen3-1.7B checkpoint. `run_math_common.sh` keeps a small model
candidate block with Qwen3-1.7B enabled and DeepSeek-R1-Distill-Qwen-1.5B
commented out, so switching models only requires moving those comments.
Override `TRAIN_FILE`, `VAL_FILE`, or `MODEL_PATH` to use other locations.

The prepared datasets are:

- `dataset/dapo17k_math500/train.parquet`: 17,917 training examples.
- `dataset/dapo17k_math500/test.parquet`: 500 MATH-500 examples.
- `dataset/math_eval_mix/eval.parquet`: 1,322 mixed evaluation examples,
  including AIME 2024, AIME 2025, AMC, OlympiadBench, Minerva, and MATH-500.

Regenerate them with:

```bash
python dataset/dapo17k_math500/process.py \
  --local-dir dataset/dapo17k_math500

python dataset/math_eval_mix/process.py \
  --sources-json dataset/math_eval_mix/sources.local.json \
  --output dataset/math_eval_mix/eval.parquet
```

GDPO normalizes `accuracy_reward` and `length_reward` independently before
summing them. PAPO uses the same normalized reward dimensions with sign-aware
`primary_aux_tanh` fusion. `PAPO_AUXILIARY_BETA` controls the auxiliary reward
weight and defaults to `0.5`.

The H20 defaults keep rollout batching at `MAX_NUM_BATCHED_TOKENS=32768` while
limiting actor old-log-prob batches to `PPO_MAX_TOKEN_LEN_PER_GPU=16384`.
Remove-padding and entropy chunking (`ENTROPY_CHUNK_SIZE=256`) are enabled to
avoid materializing oversized full-vocabulary entropy intermediates.

All other environment variables in `run_math_common.sh` can be overridden.
Extra command-line arguments are passed through as Hydra overrides.

The scripts currently set `trainer.use_v1=False` because the local `verl`
environment does not include the optional `transfer_queue` package required by
the V1 trainer. The legacy Ray trainer remains fully supported by these
GDPO/PAPO integrations.

For the default `ROLLOUT_TP_SIZE=1`, the scripts use vLLM's `uni` executor so
each GPU replica runs in one process without an extra TCPStore. Set
`VLLM_DISTRIBUTED_EXECUTOR_BACKEND=mp` explicitly when using tensor parallelism
or when the deployment requires vLLM multiprocessing.
