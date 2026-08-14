# Copyright 2026 Bytedance Ltd. and/or its affiliates
# Licensed under the Apache License, Version 2.0 (the "License");

import numpy as np
from omegaconf import OmegaConf

from verl.trainer.ppo.ray_trainer import RayPPOTrainer


def test_compact_validation_logging_returns_configured_rewards_and_tool_usage():
    trainer = object.__new__(RayPPOTrainer)
    trainer.config = OmegaConf.create(
        {
            "algorithm": {
                "reward_logging_keys": ["accuracy_reward", "tool_efficiency_reward"],
                "reward_logging_detailed": False,
            }
        }
    )

    metrics = trainer._val_metrics_update(
        data_sources=np.array(["cesun/When2Tool", "cesun/When2Tool"]),
        sample_uids=["task-1", "task-2"],
        reward_extra_infos_dict={
            "reward": [1.0, 1.5],
            "accuracy_reward": [0.0, 1.0],
            "tool_efficiency_reward": [1.0, 0.5],
            "tool_call_count": [0.0, 1.0],
            "tool_budget": [1.0, 2.0],
        },
        sample_turns=[],
    )

    assert metrics == {
        "val/reward/accuracy_reward": 0.5,
        "val/reward/tool_efficiency_reward": 0.75,
        "val/tool_calls/mean": 0.5,
        "val/tool_calls_per_budget/mean": 0.25,
    }
    assert not any(key.startswith(("val-core/", "val-aux/")) for key in metrics)
