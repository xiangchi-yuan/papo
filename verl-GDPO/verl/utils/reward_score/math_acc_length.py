# Copyright 2024 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Math reward adapter for the shared GPPO/GDPO training pipeline.

This module keeps the same reward interface as the tool-use RLLA reward:
    total_score, format_score, correctness_score, length_score

`correctness_score` is answer accuracy; `length_score` is a binary auxiliary
reward controlled by MATH_LENGTH_TARGET.
"""

import os

from verl.utils.reward_score import math as math_reward


def _extract_assistant_response(solution_str: str) -> str:
    """Best-effort extraction of the assistant response from common chat templates."""
    if "<|im_start|>assistant" in solution_str:
        return solution_str.split("<|im_start|>assistant")[-1].split("<|im_end|>")[0].strip()
    if "<|start_header_id|>assistant<|end_header_id|>" in solution_str:
        return solution_str.split("<|start_header_id|>assistant<|end_header_id|>")[-1].split("<|eot_id|>")[0].strip()
    if "<｜Assistant｜>" in solution_str:
        return solution_str.split("<｜Assistant｜>")[-1].split("<｜end▁of▁sentence｜>")[0].strip()
    return solution_str


def _boxed_format_score(response: str) -> float:
    return 1.0 if math_reward.last_boxed_only_string(response) is not None else 0.0


def _length_score(response: str, response_length=None) -> float:
    """Binary token-length reward: 1 if response length <= target, otherwise 0."""
    target = int(os.getenv("MATH_LENGTH_TARGET", "512"))
    if response_length is None:
        response_length = len(response.split())
    return 1.0 if int(response_length) <= target else 0.0


def compute_score(solution_str, ground_truth, step=0, response_length=None, **kwargs):
    """Return (total, format, correctness, length) for math tasks.

    Environment knobs:
      - MATH_LENGTH_TARGET: token length threshold for binary length reward.
      - MATH_CORRECTNESS_REWARD_SCALE: multiplier for accuracy reward.
      - MATH_LENGTH_REWARD_SCALE: multiplier for length reward in total score.
      - MATH_FORMAT_REWARD_SCALE: multiplier for boxed-format reward in total score.
    """
    del step, kwargs

    response = _extract_assistant_response(solution_str)

    correctness_score = float(math_reward.compute_score(response, ground_truth))
    format_score = _boxed_format_score(response)
    length_score = _length_score(response, response_length=response_length)

    correctness_scale = float(os.getenv("MATH_CORRECTNESS_REWARD_SCALE", "1.0"))
    length_scale = float(os.getenv("MATH_LENGTH_REWARD_SCALE", "1.0"))
    format_scale = float(os.getenv("MATH_FORMAT_REWARD_SCALE", "0.0"))

    total_score = (correctness_scale * correctness_score +
                   length_scale * length_score +
                   format_scale * format_score)
    return total_score, format_score, correctness_score, length_score
