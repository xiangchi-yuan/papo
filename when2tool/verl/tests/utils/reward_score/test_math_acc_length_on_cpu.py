# Copyright 2024 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");

from verl.utils.reward_score.math_acc_length import compute_score


def test_math_acc_length_returns_gdpo_components(monkeypatch):
    monkeypatch.setenv("MATH_LENGTH_TARGET", "8")
    monkeypatch.setenv("MATH_FORMAT_REWARD_SCALE", "0.0")

    result = compute_score(
        data_source="math_eval/aime24",
        solution_str="Reasoning. Therefore, the answer is \\boxed{70}.",
        ground_truth="70",
        extra_info={"response_length": 8},
    )

    assert result == {
        "score": 2.0,
        "accuracy_reward": 1.0,
        "length_reward": 1.0,
        "format_reward": 1.0,
    }


def test_math_acc_length_uses_response_token_length(monkeypatch):
    monkeypatch.setenv("MATH_LENGTH_TARGET", "8")

    result = compute_score(
        data_source="math_eval/aime24",
        solution_str="\\boxed{70}",
        ground_truth="70",
        extra_info={"response_length": 9},
    )

    assert result["accuracy_reward"] == 1.0
    assert result["length_reward"] == 0.0
    assert result["score"] == 1.0
