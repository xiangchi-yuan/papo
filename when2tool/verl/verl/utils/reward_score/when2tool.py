# Copyright 2026 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
"""Primary accuracy plus tool-call efficiency reward for When2Tool."""

from __future__ import annotations

import ast
import os
import re
from typing import Any


def _extract_last_boxed(text: str) -> str:
    marker = r"\boxed{"
    start = text.rfind(marker)
    if start < 0:
        return ""
    index = start + len(marker)
    depth = 1
    value = []
    while index < len(text):
        char = text[index]
        if char == "{":
            depth += 1
            value.append(char)
        elif char == "}":
            depth -= 1
            if depth == 0:
                return "".join(value).strip()
            value.append(char)
        else:
            value.append(char)
        index += 1
    return ""


def _normalize_structured(value: Any) -> Any:
    if isinstance(value, tuple):
        value = list(value)
    if isinstance(value, list):
        return [_normalize_structured(item) for item in value]
    if isinstance(value, dict):
        return {key: _normalize_structured(item) for key, item in value.items()}
    if isinstance(value, str):
        stripped = value.strip()
        if re.fullmatch(r"[-+]?\d+", stripped):
            return int(stripped)
        if re.fullmatch(r"[-+]?(?:\d+\.\d*|\d*\.\d+)", stripped):
            return float(stripped)
        return stripped
    return value


def _parse_structured(text: str) -> Any | None:
    try:
        return _normalize_structured(ast.literal_eval(text.strip()))
    except (SyntaxError, ValueError, TypeError):
        return None


def _normalize_scalar(text: str) -> str:
    value = re.sub(r"\s+", " ", str(text).strip())
    if len(value) >= 2 and value[0] == value[-1] and value[0] in {"'", '"'}:
        value = value[1:-1].strip()
    value = re.sub(r"\\text\s*\{([^}]*)\}", r"\1", value)
    value = re.sub(r"\\mathrm\s*\{([^}]*)\}", r"\1", value)
    value = value.replace("{", "").replace("}", "").replace("\\", "")
    return re.sub(r"\s+", " ", value).strip().lower()


def _answers_match(prediction: str, ground_truth: str) -> bool:
    prediction_structured = _parse_structured(prediction)
    ground_truth_structured = _parse_structured(ground_truth)
    if prediction_structured is not None and ground_truth_structured is not None:
        return prediction_structured == ground_truth_structured
    normalized_ground_truth = _normalize_scalar(ground_truth)
    return bool(normalized_ground_truth) and _normalize_scalar(prediction) == normalized_ground_truth


def _tool_call_count(solution_str: str, extra_info: dict[str, Any]) -> int:
    count = extra_info.get("tool_call_count")
    if count is not None:
        try:
            return max(0, int(count))
        except (TypeError, ValueError):
            pass
    return solution_str.count("<tool_call>")


def _tool_budget(extra_info: dict[str, Any]) -> int:
    try:
        return max(0, int(extra_info.get("tool_budget", 1)))
    except (TypeError, ValueError):
        return 1


def compute_score(
    data_source: str,
    solution_str: str,
    ground_truth: str,
    extra_info: dict[str, Any] | None = None,
    **kwargs,
) -> dict[str, float]:
    """Compute R_pri + R_aux with R_aux=max(0, 1-N_call/(B+1))."""
    del data_source, kwargs
    extra_info = extra_info or {}

    prediction = _extract_last_boxed(solution_str)
    accuracy_reward = float(bool(prediction) and _answers_match(prediction, str(ground_truth)))
    tool_call_count = _tool_call_count(solution_str, extra_info)
    tool_budget = _tool_budget(extra_info)

    budget_offset = float(os.getenv("WHEN2TOOL_BUDGET_OFFSET", "1.0"))
    denominator = tool_budget + budget_offset
    if denominator <= 0:
        raise ValueError("WHEN2TOOL_BUDGET_OFFSET must make tool_budget + offset positive")
    tool_efficiency_reward = max(0.0, 1.0 - tool_call_count / denominator)

    accuracy_scale = float(os.getenv("WHEN2TOOL_ACCURACY_REWARD_SCALE", "1.0"))
    efficiency_scale = float(os.getenv("WHEN2TOOL_AUX_REWARD_SCALE", "1.0"))
    score = accuracy_scale * accuracy_reward + efficiency_scale * tool_efficiency_reward
    return {
        "score": score,
        "accuracy_reward": accuracy_reward,
        "tool_efficiency_reward": tool_efficiency_reward,
        "tool_call_count": float(tool_call_count),
        "tool_budget": float(tool_budget),
        "difficulty": str(extra_info.get("difficulty", "unknown")),
    }
