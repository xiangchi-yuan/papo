# When2Tool PPO and PAPO-PPO

This directory contains actor-critic PPO launchers for the When2Tool tool-use
setup in `examples/papo_tool`. It is intentionally separate from
`examples/papo_tool` so the existing GRPO-family scripts stay unchanged.

## Entrypoints

```bash
conda activate verl
export PYTHONNOUSERSITE=1

examples/papo_tool_ppo/run_ppo_tool.sh
examples/papo_tool_ppo/run_papo_ppo_tool.sh
```

Both scripts default to:

- `dataset/when2tool/verl_mix/train.parquet`
- `dataset/when2tool/verl_mix/test.parquet`
- `examples/papo_tool/config/when2tool_tools.yaml`
- `verl/utils/reward_score/when2tool.py`

Override `TRAIN_FILE`, `VAL_FILE`, `TOOL_CONFIG`, `MODEL_PATH`, or
`CRITIC_MODEL_PATH` to use other locations.

## PPO Baseline

`run_ppo_tool.sh` uses standard actor-critic PPO:

- `algorithm.adv_estimator=gae`
- one critic value head
- scalar reward from `accuracy_reward + tool_efficiency_reward`

## PAPO-PPO

`run_papo_ppo_tool.sh` uses token-level PAPO over PPO:

- `algorithm.adv_estimator=gae_dual`
- `algorithm.gdpo_reward_keys=["accuracy_reward","tool_efficiency_reward"]`
- `algorithm.gdpo_advantage_strategy=primary_aux_tanh`
- `critic.dual_value_heads=True`
- `critic.model.value_num_labels=2`

The critic has one value head for primary correctness and one value head for
auxiliary tool efficiency. Each head regresses toward its own unfused GAE
return. The actor receives the fused PAPO advantage. Set
`PAPO_AUXILIARY_BETA` to change the auxiliary weight.
