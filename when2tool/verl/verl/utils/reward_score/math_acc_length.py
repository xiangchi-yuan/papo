# Copyright 2024 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
"""Multi-component math reward for GRPO, GDPO, and PAPO."""

import os
from typing import Any

from verl.utils.reward_score import math_reward


def _extract_assistant_response(solution_str: str) -> str:
    if "<|im_start|>assistant" in solution_str:
        return solution_str.split("<|im_start|>assistant")[-1].split("<|im_end|>")[0].strip()
    if "<|start_header_id|>assistant<|end_header_id|>" in solution_str:
        return solution_str.split("<|start_header_id|>assistant<|end_header_id|>")[-1].split("<|eot_id|>")[0].strip()
    if "<｜Assistant｜>" in solution_str:
        return solution_str.split("<｜Assistant｜>")[-1].split("<｜end▁of▁sentence｜>")[0].strip()
    return solution_str


def _length_reward(response: str, extra_info: dict[str, Any]) -> float:
    target = int(os.getenv("MATH_LENGTH_TARGET", "512"))
    response_length = extra_info.get("response_length")
    if response_length is None:
        response_length = len(response.split())
    return 1.0 if int(response_length) <= target else 0.0


def compute_score(
    data_source: str,
    solution_str: str,
    ground_truth: str,
    extra_info: dict[str, Any] | None = None,
    **kwargs,
) -> dict[str, float]:
    """Return total and individual reward dimensions expected by GDPO."""
    del data_source, kwargs

    response = _extract_assistant_response(solution_str)
    extra_info = extra_info or {}

    accuracy_reward = float(math_reward.compute_score(response, ground_truth))
    format_reward = 1.0 if math_reward.last_boxed_only_string(response) is not None else 0.0
    length_reward = _length_reward(response, extra_info)

    accuracy_scale = float(os.getenv("MATH_CORRECTNESS_REWARD_SCALE", "1.0"))
    length_scale = float(os.getenv("MATH_LENGTH_REWARD_SCALE", "1.0"))
    format_scale = float(os.getenv("MATH_FORMAT_REWARD_SCALE", "0.0"))

    score = (
        accuracy_scale * accuracy_reward
        + length_scale * length_reward
        + format_scale * format_reward
    )
    return {
        "score": score,
        "accuracy_reward": accuracy_reward,
        "length_reward": length_reward,
        "format_reward": format_reward,
    }
