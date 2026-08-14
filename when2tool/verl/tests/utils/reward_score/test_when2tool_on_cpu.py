# Copyright 2026 Bytedance Ltd. and/or its affiliates
# Licensed under the Apache License, Version 2.0 (the "License");

from verl.utils.reward_score.when2tool import compute_score


def test_main_reward_no_call_wrong_answer():
    result = compute_score(
        data_source="cesun/When2Tool",
        solution_str=r"\boxed{wrong}",
        ground_truth="42",
        extra_info={"tool_budget": 1, "tool_call_count": 0},
    )

    assert result["accuracy_reward"] == 0.0
    assert result["tool_efficiency_reward"] == 1.0
    assert result["score"] == 1.0


def test_main_reward_one_call_correct_answer():
    result = compute_score(
        data_source="cesun/When2Tool",
        solution_str=r"\boxed{42}",
        ground_truth="42",
        extra_info={"tool_budget": 1, "tool_call_count": 1},
    )

    assert result["accuracy_reward"] == 1.0
    assert result["tool_efficiency_reward"] == 0.5
    assert result["score"] == 1.5


def test_auxiliary_reward_clamps_at_zero():
    result = compute_score(
        data_source="cesun/When2Tool",
        solution_str=r"\boxed{42}",
        ground_truth="42",
        extra_info={"tool_budget": 1, "tool_call_count": 5},
    )

    assert result["tool_efficiency_reward"] == 0.0
    assert result["score"] == 1.0


def test_strong_conflict_offset(monkeypatch):
    monkeypatch.setenv("WHEN2TOOL_BUDGET_OFFSET", "0")
    result = compute_score(
        data_source="cesun/When2Tool",
        solution_str=r"\boxed{42}",
        ground_truth="42",
        extra_info={"tool_budget": 1, "tool_call_count": 1},
    )

    assert result["tool_efficiency_reward"] == 0.0
    assert result["score"] == 1.0


def test_structured_answer_and_text_fallback_call_count():
    result = compute_score(
        data_source="cesun/When2Tool",
        solution_str='<tool_call>{"name":"sort","arguments":{}}</tool_call>\n'
        r"\boxed{[1, 2, 3]}",
        ground_truth="[1,2,3]",
        extra_info={"tool_budget": 1},
    )

    assert result["accuracy_reward"] == 1.0
    assert result["tool_call_count"] == 1.0


def test_malformed_structured_answer_does_not_crash():
    result = compute_score(
        data_source="cesun/When2Tool",
        solution_str=r"\boxed{{{1}, {2}}}",
        ground_truth="42",
        extra_info={"tool_budget": 1, "tool_call_count": 0},
    )

    assert result["accuracy_reward"] == 0.0
    assert result["tool_efficiency_reward"] == 1.0
